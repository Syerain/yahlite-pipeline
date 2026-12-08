"""阶段 0 运维命令: 已知脏数据的清理与真值标注候选表的生成。

四个子命令, 统一由 argparse 分发:

    python src/maintenance.py report-errors
        列出 processed_stage = 0 的照片 (历史扫描中判定为无法解码的记录),
        打印 id、文件名、源文件是否仍在、error 文本前 80 字。只读。

    python src/maintenance.py prune-thumbs [--apply]
        找出 data/thumbnails 下未被任何 photos.thumb_path 引用的孤儿缩略图。
        默认只做 dry-run 并打印数量与体积; 加 --apply 才实际删除, 删除前把
        待删清单写入 logs/prune-thumbs-YYYYmmdd_HHMMSS.txt。

    python src/maintenance.py export-gt [--out PATH] [--per-person N] [--noise N]
        生成真值标注候选表, 用于重建已失效的 data/ground_truth.csv。
        表头固定为 gt_person,filename,det_score,face_size, 与
        cluster_faces.load_gt 的读取格式一致。gt_person 列预填机器分组名,
        噪声样本写成 noise_001 起的唯一序号: 未归簇的人脸彼此没有同一性证据,
        评测时默认视作不同人物, 否则会把互不相干的脸算成同一个人而虚低召回。
        该文件只是候选表, 须人工改错并合并同一人的多行之后才可用于评测。

    python src/maintenance.py db-stats
        日常体检: 三表行数、processed_stage 分布、photo_metrics 覆盖率、
        persons 命名与核查数量、thumb_path 与磁盘文件的一致性 (非空行数、
        存在与缺失、孤儿数)、data 各子目录的文件数与体积。只读, 不删任何文件。

安全约定:
  1. 除 prune-thumbs --apply 外全部只读; 破坏性操作必须显式加 --apply。
  2. prune-thumbs 只在 cfg.THUMBS_DIR 的第一层删除普通文件, 不递归、
     不跟随符号链接、不触碰该目录之外的任何路径。
  3. 路径一律取自 config 常量, 不写死绝对路径。

退出码: 0 表示成功; 1 表示执行中出现可报告的失败 (例如个别文件删不掉);
2 表示参数非法。参数非法一律在打开数据库之前判定, 避免无谓的副作用。
"""
from __future__ import annotations

import argparse
import csv
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
# 错误提示走 stderr, 同样固定为 UTF-8, 否则 Windows 管道下中文会乱码;
# 被重定向到非文本流时 (例如测试捕获) 跳过, 不影响本模块导入。
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import config as cfg
import db

ERROR_TEXT_MAX = 80          # report-errors 截断 error 文本的字数
GT_HEADER = ("gt_person", "filename", "det_score", "face_size")
GT_DEFAULT_NAME = "gt_candidates.csv"
NOISE_LABEL_PREFIX = "noise"  # 未归簇样本的 gt_person 前缀, 实际写成 noise_001
MIN_PER_PERSON = 1           # --per-person 合法下限
MIN_NOISE = 0                # --noise 合法下限


# ---------------------------------------------------------------- 通用工具

def open_db() -> sqlite3.Connection:
    """按 db.connect 的参数开库, 并由 db.init_db 保证 schema 是最新的。

    建库与迁移都交给 db 模块, 本文件不重复实现连接参数。
    """
    conn = db.connect()
    db.init_db(conn)
    return conn


def clip_text(text, limit: int = ERROR_TEXT_MAX) -> str:
    """把多行错误信息压成单行, 超过上限则截断并加省略号。"""
    flat = " ".join(str(text).split()) if text else ""
    if not flat:
        return "(无)"
    return flat if len(flat) <= limit else flat[:limit] + "..."


def human_size(num_bytes: int) -> str:
    """字节数转人类可读形式 (MB 保留两位小数)。"""
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def norm_path(path) -> str:
    """规范化路径用于集合比较: 绝对化 + 统一大小写 (Windows 不区分大小写)。"""
    return os.path.normcase(os.path.abspath(str(path)))


# ---------------------------------------------------------------- report-errors

def cmd_report_errors(_args) -> int:
    """列出无法解码的照片, 并统计其中源文件已不存在于磁盘的条数。只读。"""
    conn = open_db()
    try:
        rows = conn.execute(
            "SELECT id, filename, path, error FROM photos "
            "WHERE processed_stage = 0 ORDER BY id"
        ).fetchall()
    finally:
        conn.close()

    missing = 0
    print(f"processed_stage = 0 的记录共 {len(rows)} 条")
    for r in rows:
        src = Path(r["path"]) if r["path"] else None
        exists = bool(src and src.is_file())
        if not exists:
            missing += 1
        print(f"  id={r['id']:<6} 文件名={r['filename'] or '(空)'} "
              f"源文件={'存在' if exists else '缺失'} "
              f"error={clip_text(r['error'])}")
    print(f"总数 {len(rows)} 条, 其中源文件已不存在 {missing} 条")
    return 0


# ---------------------------------------------------------------- prune-thumbs

def collect_thumb_refs(conn: sqlite3.Connection) -> set:
    """返回被 photos.thumb_path 引用的规范化路径集合。只取非空值。"""
    refs = set()
    for r in conn.execute(
            "SELECT thumb_path FROM photos "
            "WHERE thumb_path IS NOT NULL AND thumb_path <> ''"):
        refs.add(norm_path(r[0]))
    return refs


def collect_thumb_files() -> list:
    """列出 cfg.THUMBS_DIR 第一层的普通文件。

    不递归子目录, 跳过符号链接与目录本身: 本命令的删除范围仅限该目录内的
    普通文件, 目录结构一律不动。
    """
    root = cfg.THUMBS_DIR
    files = []
    if not root.is_dir():
        return files
    for p in sorted(root.iterdir()):
        if p.is_symlink() or not p.is_file():
            continue
        files.append(p)
    return files


def find_orphans(conn: sqlite3.Connection) -> tuple:
    """返回 (目录内普通文件列表, 孤儿清单, 孤儿合计字节)。

    孤儿清单元素为 (路径, 字节数) 二元组: 体积在扫描时一次性取定, 之后写清单
    与删除都复用该值, 避免同一文件被重复 stat, 也避免删除后取不到体积。
    """
    files = collect_thumb_files()
    refs = collect_thumb_refs(conn)
    orphans = []
    for p in files:
        if norm_path(p) in refs:
            continue
        try:
            size = p.stat().st_size
        except OSError:
            continue          # 扫描与 stat 之间文件消失, 按非孤儿处理
        orphans.append((p, size))
    total = sum(size for _p, size in orphans)
    return files, orphans, total


def write_manifest(orphans: list, total_bytes: int) -> Path:
    """把待删清单写入 logs/prune-thumbs-YYYYmmdd_HHMMSS.txt 以便追溯。"""
    cfg.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = cfg.LOGS_DIR / f"prune-thumbs-{stamp}.txt"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# prune-thumbs 待删清单\n")
        f.write(f"# 生成时间: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write(f"# 缩略图目录: {cfg.THUMBS_DIR}\n")
        f.write(f"# 文件数: {len(orphans)}, 合计字节: {total_bytes}\n")
        f.write("# 格式: 绝对路径<TAB>字节数\n")
        for p, size in orphans:
            f.write(f"{p}\t{size}\n")
    return path


def delete_orphans(orphans: list) -> tuple:
    """删除孤儿文件, 返回 (成功数, 失败数)。

    删除前逐项复核两条前置条件: 目标必须是 cfg.THUMBS_DIR 的直接子项,
    且必须是普通文件 (非符号链接、非目录)。任一条件不满足即跳过并计入失败,
    保证不会递归删除目录, 也不会误删目录之外的路径。
    """
    root = Path(os.path.abspath(str(cfg.THUMBS_DIR)))
    ok = bad = 0
    for p, _size in orphans:
        try:
            real = Path(os.path.abspath(str(p)))
            if real.parent != root or real.is_symlink() or not real.is_file():
                bad += 1
                print(f"  跳过 (不在目标目录或不满足普通文件条件): {p}")
                continue
            real.unlink()
            ok += 1
        except OSError as exc:
            bad += 1
            print(f"  删除失败 {p}: {exc}")
    return ok, bad


def cmd_prune_thumbs(args) -> int:
    """清理未被 photos.thumb_path 引用的孤儿缩略图。默认 dry-run。"""
    conn = open_db()
    try:
        files, orphans, total = find_orphans(conn)
    finally:
        conn.close()

    print(f"缩略图目录: {cfg.THUMBS_DIR}")
    print(f"目录内普通文件 {len(files)} 个, 其中被 thumb_path 引用 "
          f"{len(files) - len(orphans)} 个")
    print(f"孤儿缩略图 {len(orphans)} 个, 合计 {human_size(total)} "
          f"({total} 字节)")
    print(f"将删除 {len(orphans)} 个文件, 合计 {human_size(total)}")

    if not args.apply:
        print("当前为 dry-run, 未删除任何文件; 确认无误后加 --apply 实际删除")
        return 0
    if not orphans:
        print("没有需要删除的文件")
        return 0

    manifest = write_manifest(orphans, total)
    print(f"待删清单已写入: {manifest}")
    ok, bad = delete_orphans(orphans)
    print(f"已删除 {ok} 个文件, 合计 {human_size(total)}; 失败 {bad} 个")
    return 0 if bad == 0 else 1


# ---------------------------------------------------------------- export-gt

def gt_key(filename: str, det_score: float, face_size: float) -> tuple:
    """真值表的匹配键, 取值即写入 CSV 的文本, 保证去重口径与落盘内容一致。

    cluster_faces.match_gt 以 (filename, det_score, face_size) 做容差匹配,
    三元组重复会让匹配退化为任意配对, 因此这里按写出的两位小数去重。
    """
    return (filename, f"{float(det_score):.2f}", f"{float(face_size):.2f}")


def noise_label(index: int) -> str:
    """噪声样本的唯一人物标识, 形如 noise_001、noise_002。

    未归簇的人脸彼此之间没有任何同一性证据, 因此每条噪声样本各自算一个人物。
    若共用 "noise" 一个名字, 评测口径会把它们当成同一个人: 这些互不相干的脸
    一旦落在不同预测簇, 每一对都被记为漏召回, 召回率随之虚低, 且这种偏差与
    聚类质量无关, 会掩盖真实问题。故按序号逐条区分。
    """
    return f"{NOISE_LABEL_PREFIX}_{index:03d}"


def fetch_group_faces(conn: sqlite3.Connection, cluster_id: int) -> list:
    """取某个已命名组内达到质量门槛的人脸, 检测分高者在前。

    质量门槛与 cluster_faces.load_qualifying 完全一致: det_score 不低于
    cfg.DET_SCORE_MIN 且 face_size 不低于 cfg.FACE_MIN_PX。
    """
    return conn.execute(
        """SELECT p.filename, f.det_score, f.face_size
           FROM faces f JOIN photos p ON p.id = f.photo_id
           WHERE f.cluster_id = ?
             AND f.det_score >= ? AND f.face_size >= ?
           ORDER BY f.det_score DESC, f.face_size DESC, f.id ASC""",
        (cluster_id, cfg.DET_SCORE_MIN, cfg.FACE_MIN_PX)).fetchall()


def fetch_noise_faces(conn: sqlite3.Connection, limit: int) -> list:
    """取未归簇 (cluster_id IS NULL) 的合格人脸, 检测分高者在前。

    limit 为需求条数; 因去重可能丢弃少量候选, 内部多取一些再逐条筛选。
    photo_id 与 face id 一并取出: 前者用于给噪声样本按片序编号, 后者用作同片
    多人时的稳定次序, 使同一批数据重复导出得到完全相同的标识。
    """
    return conn.execute(
        """SELECT f.id, f.photo_id, p.filename, f.det_score, f.face_size
           FROM faces f JOIN photos p ON p.id = f.photo_id
           WHERE f.cluster_id IS NULL
             AND f.det_score >= ? AND f.face_size >= ?
           ORDER BY f.det_score DESC, f.face_size DESC, f.id ASC
           LIMIT ?""",
        (cfg.DET_SCORE_MIN, cfg.FACE_MIN_PX, max(1, limit) * 5 + 20)).fetchall()


def cmd_export_gt(args) -> int:
    """生成真值标注候选表: 每个已命名组取 N 张, 另取若干未归簇样本作噪声。

    候选表的 gt_person 列预填机器分组名 (组名) 或 noise_001 起的噪声序号,
    只是人工修正的起点。真正用于评测前必须人工改错、并合同一人的多行, 否则
    用机器结果评机器结果属循环验证, 指标没有判别力。
    """
    out = Path(args.out) if args.out else cfg.DATA_DIR / GT_DEFAULT_NAME
    conn = open_db()
    try:
        groups = conn.execute(
            "SELECT cluster_id, name FROM persons "
            "WHERE TRIM(name) <> '' ORDER BY cluster_id").fetchall()
        rows = []
        seen = set()          # 已写入的三元组, 全局唯一
        used_groups = 0
        for g in groups:
            faces = fetch_group_faces(conn, g["cluster_id"])
            picked = 0
            for f in faces:
                if picked >= args.per_person:
                    break
                key = gt_key(f["filename"], f["det_score"], f["face_size"])
                if key in seen:      # 三元组已被别的行占用, 换下一张
                    continue
                seen.add(key)
                rows.append((g["name"], key[0], key[1], key[2]))
                picked += 1
            if picked:
                used_groups += 1
        noise_rows = 0
        if args.noise > 0:
            noise_picks = []        # (photo_id, face_id, 三元组)
            used_photos = set()     # 每张照片最多取一张噪声脸
            for f in fetch_noise_faces(conn, args.noise):
                if len(noise_picks) >= args.noise:
                    break
                key = gt_key(f["filename"], f["det_score"], f["face_size"])
                if key in seen or f["photo_id"] in used_photos:
                    continue
                used_photos.add(f["photo_id"])
                seen.add(key)
                noise_picks.append((f["photo_id"], f["id"], key))
            # 序号按 photo_id 升序连续分配: 选中集合先按片序排序再编号, 同一批
            # 数据重复导出会得到完全相同的 noise_001 至 noise_0NN, 便于人工对照。
            # 取样限制为每片一张, 因为同片两张未归簇脸既可能是两个人合影, 也可能
            # 是同一个人的两次检测; 一律标成两个人物会在它们被正确合并时记成误并,
            # 反而污染精确率, 故不冒这个风险。
            noise_picks.sort(key=lambda item: (item[0], item[1]))
            for idx, (_photo_id, _face_id, key) in enumerate(noise_picks, 1):
                rows.append((noise_label(idx), key[0], key[1], key[2]))
            noise_rows = len(noise_picks)
    finally:
        conn.close()

    rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(GT_HEADER)
        w.writerows(rows)

    dup = len(rows) - len({(r[1], r[2], r[3]) for r in rows})
    print(f"[export-gt] 输出: {out}")
    print(f"  行数 {len(rows)} (涉及组 {used_groups} 个, 噪声 {noise_rows} 行)")
    print(f"  每组上限 {args.per_person} 张, 噪声目标 {args.noise} 行")
    print(f"  质量门槛: det_score >= {cfg.DET_SCORE_MIN}, "
          f"face_size >= {cfg.FACE_MIN_PX}")
    print(f"  三元组重复检查: {'发现 ' + str(dup) + ' 个重复' if dup else '无重复'}")
    print(f"  gt_person 取值: 机器组名 {used_groups} 个, 噪声标识 "
          f"{noise_label(1) if noise_rows else '(无)'}"
          + (f" 至 {noise_label(noise_rows)}" if noise_rows else ""))
    print("  提示: 本文件是候选表, 需人工把错分的行改成正确人名、把同一人的多行"
          "统一成同一个名字之后才可用于 --eval; 当前 gt_person 预填的是机器分组名, "
          "直接评测属循环验证, 结果没有判别力。")
    return 0 if dup == 0 else 1


# ---------------------------------------------------------------- db-stats

def dir_usage(root: Path) -> tuple:
    """递归统计目录下的普通文件数与字节数 (不跟随符号链接)。"""
    count = total = 0
    for cur, _dirs, names in os.walk(root):
        for name in names:
            p = Path(cur) / name
            try:
                if p.is_symlink() or not p.is_file():
                    continue
                total += p.stat().st_size
            except OSError:
                continue
            count += 1
    return count, total


def thumb_ref_stats(conn: sqlite3.Connection) -> dict:
    """统计 thumb_path 的引用数与磁盘一致性。只读, 不删除任何文件。

    口径说明一: 同内容的精确重复照片共用同一个内容寻址缩略图 (文件名取自
    file_hash 前 32 位), 因此 thumb_path 非空的行数会大于去重后的引用路径数,
    两者要分开报, 否则比对目录文件数时会出现差额来源不明的情况。

    口径说明二: 孤儿数等于目录内普通文件数减去去重后的 thumb_path 非空
    路径数, 不能改用照片总数减去目录文件数。照片总数里含 thumb_path 为空的
    失败记录与共用同一张缩略图的重复行, 这样算会明显低估孤儿数。

    返回值各键: rows (非空行数), refs (去重后路径数), exists (文件存在的行数),
    missing (文件缺失的 photo_id 与路径列表), files (目录内普通文件数),
    orphans (孤儿数), dir_ok (缩略图目录是否存在)。
    """
    rows = conn.execute(
        "SELECT id, thumb_path FROM photos "
        "WHERE thumb_path IS NOT NULL AND thumb_path <> '' ORDER BY id").fetchall()
    dir_ok = cfg.THUMBS_DIR.is_dir()
    files = collect_thumb_files()
    refs = set()
    missing = []
    exists = 0
    for r in rows:
        p = Path(r["thumb_path"])
        refs.add(norm_path(p))
        try:
            ok = p.is_file()
        except OSError:
            ok = False
        if ok:
            exists += 1
        else:
            missing.append((r["id"], r["thumb_path"]))
    return {"rows": len(rows), "refs": len(refs), "exists": exists,
            "missing": missing, "files": len(files),
            "orphans": len(files) - len(refs) if dir_ok else 0,
            "dir_ok": dir_ok}


def cmd_db_stats(_args) -> int:
    """打印三表行数、阶段分布、指标覆盖率、命名与核查数量、缩略图一致性、
    data 目录占用。只读。"""
    conn = open_db()
    try:
        counts = db.table_counts(conn)
        stages = db.stage_counts(conn)
        has_metrics = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='photo_metrics'"
        ).fetchone() is not None
        named = conn.execute(
            "SELECT COUNT(*) FROM persons WHERE TRIM(name) <> ''").fetchone()[0]
        reviewed = conn.execute(
            "SELECT COUNT(*) FROM persons WHERE reviewed = 1").fetchone()[0]
        photos = counts.get("photos", 0)
        thumbs = thumb_ref_stats(conn)
        if has_metrics:
            metric_rows = conn.execute(
                "SELECT COUNT(*) FROM photo_metrics").fetchone()[0]
            metric_photos = conn.execute(
                "SELECT COUNT(DISTINCT photo_id) FROM photo_metrics").fetchone()[0]
        else:
            metric_rows = metric_photos = 0
    finally:
        conn.close()

    print(f"数据库: {cfg.DB_PATH}")
    print("表行数:")
    for name in ("photos", "faces", "persons"):
        print(f"  {name:<8} {counts.get(name, 0):>8}")
    others = [n for n in counts if n not in ("photos", "faces", "persons")]
    if others:
        print(f"  其他表   {', '.join(f'{n}={counts[n]}' for n in others)}")

    print("processed_stage 分布:")
    for stage in sorted(stages):
        n = stages[stage]
        pct = n / photos if photos else 0.0
        print(f"  stage={stage:<3} {n:>8} ({pct:6.2%})")

    if has_metrics:
        cov = metric_photos / photos if photos else 0.0
        print(f"photo_metrics 覆盖率: {metric_photos}/{photos} 张 ({cov:.2%}), "
              f"指标行数 {metric_rows}")
    else:
        print("photo_metrics: 表不存在, 阶段 1 指标尚未回填")

    print(f"persons: 已命名 {named} 个, 已核查 {reviewed} 个")

    print("thumb_path 一致性检查 (只读, 不删除):")
    if not thumbs["dir_ok"]:
        print(f"  缩略图目录不存在: {cfg.THUMBS_DIR}")
    print(f"  thumb_path 非空行数 {thumbs['rows']}, "
          f"去重后引用路径 {thumbs['refs']} 条")
    print(f"  引用文件存在 {thumbs['exists']} 条, "
          f"缺失 {len(thumbs['missing'])} 条")
    for pid, path in thumbs["missing"][:10]:
        print(f"    缺失 photo_id={pid} path={path}")
    print(f"  目录内普通文件 {thumbs['files']} 个, 孤儿 {thumbs['orphans']} 个 "
          f"(目录文件数 {thumbs['files']} 减去去重后引用路径 {thumbs['refs']})")

    print(f"data 目录: {cfg.DATA_DIR}")
    if cfg.DATA_DIR.is_dir():
        for sub in sorted(p for p in cfg.DATA_DIR.iterdir() if p.is_dir()):
            count, total = dir_usage(sub)
            print(f"  {sub.name:<16} {count:>7} 个文件  {human_size(total)}")
        top_n = top_bytes = 0
        for p in sorted(cfg.DATA_DIR.iterdir()):
            if p.is_dir() or not p.is_file():
                continue
            top_n += 1
            top_bytes += p.stat().st_size
        print(f"  {'(顶层文件)':<16} {top_n:>7} 个文件  {human_size(top_bytes)}")
    return 0


# ---------------------------------------------------------------- 入口

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="maintenance.py",
        description="阶段 0 运维命令: 脏数据清理与真值候选表生成")
    sub = ap.add_subparsers(dest="cmd", required=True,
                            metavar="{report-errors,prune-thumbs,export-gt,db-stats}")

    p1 = sub.add_parser("report-errors",
                        help="列出 processed_stage=0 的记录 (只读)")
    p1.set_defaults(func=cmd_report_errors)

    p2 = sub.add_parser("prune-thumbs",
                        help="清理未被引用的孤儿缩略图 (默认 dry-run)")
    p2.add_argument("--apply", action="store_true",
                    help="实际删除孤儿缩略图, 缺省只打印将要删除的数量与体积")
    p2.set_defaults(func=cmd_prune_thumbs)

    p3 = sub.add_parser("export-gt", help="生成真值标注候选表")
    p3.add_argument("--out", default="",
                    help=f"输出 CSV 路径, 缺省为 data/{GT_DEFAULT_NAME}")
    p3.add_argument("--per-person", type=int, default=4,
                    help=f"每个已命名组取几张人脸, 必须 >= {MIN_PER_PERSON}")
    p3.add_argument("--noise", type=int, default=20,
                    help=f"未归簇噪声样本行数, 必须 >= {MIN_NOISE}")
    p3.set_defaults(func=cmd_export_gt)

    p4 = sub.add_parser("db-stats", help="日常体检汇总 (只读)")
    p4.set_defaults(func=cmd_db_stats)
    return ap


def validate(args) -> str:
    """执行前的参数校验, 返回空串表示通过, 否则返回错误说明。

    校验集中在打开数据库之前进行, 参数非法时不会产生任何副作用。
    """
    if args.cmd == "export-gt":
        if args.per_person < MIN_PER_PERSON:
            return (f"--per-person 必须不小于 {MIN_PER_PERSON}, "
                    f"收到 {args.per_person}")
        if args.noise < MIN_NOISE:
            return f"--noise 必须不小于 {MIN_NOISE}, 收到 {args.noise}"
        if args.out:
            target = Path(args.out)
            if target.exists() and target.is_dir():
                return f"--out 指向的是目录而不是文件: {target}"
    return ""


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    err = validate(args)
    if err:
        print(f"错误: {err}", file=sys.stderr)
        return 2
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
