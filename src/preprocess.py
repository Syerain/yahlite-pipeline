"""Stage 1: scan -> hash -> pHash dedupe -> EXIF -> thumbnail -> quality.

Resumable: existing rows with identical file_hash are skipped.
Usage:
    python src/preprocess.py
"""
from __future__ import annotations

import hashlib
import math
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import config as cfg
import db
import metrics

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps

THUMB_MAX_SIDE = 512
THUMB_JPEG_Q = 85
PHASH_DUP_HAMMING = 8   # <=8 视为近重复


def file_sha(path: Path) -> str:
    h = hashlib.blake2b(digest_size=32)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_pil(path: Path) -> Image.Image:
    """中文路径安全解码 + 按 EXIF 方向转正。返回 RGB 图。"""
    img = Image.open(str(path))
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def quality_score(img: Image.Image) -> float:
    """清晰度(Laplacian方差) x 曝光健康度，廉价启发式，用于封面挑选。"""
    im = img.copy()
    im.thumbnail((1000, 1000))
    gray = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
    sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
    brightness = float(gray.mean())
    exposure = 1.0 - abs(brightness - 128.0) / 128.0
    return round(math.log10(sharp + 1.0) * (0.5 + 0.5 * exposure), 3)


def dms_to_deg(dms) -> float:
    d, m, s = (float(x) for x in dms)
    return d + m / 60.0 + s / 3600.0


def read_exif(img: Image.Image) -> dict:
    ex = img.getexif()
    out = {
        "orientation": ex.get(274),
        "camera": f"{ex.get(271, '')} {ex.get(272, '')}".strip() or None,
        "shot_time": None, "gps_lat": None, "gps_lon": None,
    }
    dt = ex.get(36867) or ex.get(306)
    if dt:
        s = str(dt).strip()
        if len(s) >= 19 and s[4] == ":" and s[7] == ":":
            out["shot_time"] = f"{s[0:4]}-{s[5:7]}-{s[8:10]}T{s[11:19]}"
    gps = ex.get_ifd(0x8825)
    try:
        if gps and 2 in gps and 4 in gps:
            lat, lon = dms_to_deg(gps[2]), dms_to_deg(gps[4])
            if str(gps.get(1, "")).upper() == "S":
                lat = -lat
            if str(gps.get(3, "")).upper() == "W":
                lon = -lon
            out["gps_lat"], out["gps_lon"] = round(lat, 6), round(lon, 6)
    except Exception:
        pass
    return out


def process_one(conn, path: Path) -> str:
    """Returns: 'ok' | 'skip' | 'error:<msg>'"""
    fhash = file_sha(path)
    st = path.stat()
    row = conn.execute(
        "SELECT id, file_hash, processed_stage FROM photos WHERE path=?",
        (str(path),)).fetchone()
    if row and row["file_hash"] == fhash and row["processed_stage"] >= 1:
        return "skip"

    img = decode_pil(path)
    w, h = img.size
    phash = str(imagehash.phash(img))
    exif = read_exif(img)

    thumb = img.copy()
    thumb.thumbnail((THUMB_MAX_SIDE, THUMB_MAX_SIDE))
    thumb_path = cfg.THUMBS_DIR / f"{fhash[:32]}.jpg"
    thumb.save(str(thumb_path), "JPEG", quality=THUMB_JPEG_Q)
    qscore = quality_score(img)

    # L0 确定性像素统计。输入是被解码并按 EXIF 转正后的原图, 与宽高字段同源;
    # metrics_for 内部自行缩放, 不再读盘, 因此两个写库分支共用这一次计算结果。
    mvals = metrics.metrics_for(img, path.name)

    if row is None:
        # 路径未登记过 -> 插入新行。
        # image_uid 在此一并写入，算式与 db.init_db 的回填语句完全一致。否则新行
        # 的 uid 为 NULL，要等下一次 init_db 才补齐，而工作台的 /image/<uid> 与
        # /api/move 都以 uid 为主键，两步之间这批照片无法预览也无法移动。
        cur = conn.execute(
            """INSERT INTO photos(path, filename, ext, file_hash, file_size, mtime,
                 width, height, phash, shot_time, gps_lat, gps_lon, camera,
                 orientation, quality_score, thumb_path, image_uid, processed_stage)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,
                 'i' || substr(?, 1, 24), 1)""",
            (str(path), path.name, path.suffix.lower(), fhash,
             st.st_size, st.st_mtime, w, h, phash,
             exif["shot_time"], exif["gps_lat"], exif["gps_lon"], exif["camera"],
             exif["orientation"], qscore, str(thumb_path), fhash))
        metrics.write_metrics(conn, cur.lastrowid, mvals)
        return "ok"

    # 路径已登记但内容变了 -> 原地更新，绝不删行。
    # 保留 id 与人工归属 person_id/person_score；随内容失效的字段整体刷新。
    # image_uid 的算式与 db.init_db 完全一致（同一个 SQL 表达式，同一份
    # file_hash），只是把常量换成绑定参数，因此两者对同一内容必然同值。
    #
    # 删除旧 faces 与刷新照片行必须同生共死：若删完 faces 而更新失败，该照片会
    # 丢失全部人脸与 cluster_id。这里用 SAVEPOINT 而不是 with conn，因为 with conn
    # 会提前提交外层按 BATCH_COMMIT 累积的批量事务。
    conn.execute("SAVEPOINT content_change")
    try:
        conn.execute("DELETE FROM faces WHERE photo_id=?", (row["id"],))
        conn.execute(
            """UPDATE photos SET filename=?, ext=?, file_hash=?, file_size=?, mtime=?,
                 width=?, height=?, phash=?, shot_time=?, gps_lat=?, gps_lon=?,
                 camera=?, orientation=?, quality_score=?, thumb_path=?,
                 image_uid='i' || substr(?, 1, 24), scene_emb=NULL,
                 processed_stage=1, error=NULL, updated_at=datetime('now')
               WHERE id=?""",
            (path.name, path.suffix.lower(), fhash, st.st_size, st.st_mtime,
             w, h, phash, exif["shot_time"], exif["gps_lat"], exif["gps_lon"],
             exif["camera"], exif["orientation"], qscore, str(thumb_path),
             fhash, row["id"]))
        # 指标行放在同一个 SAVEPOINT 内: 照片行刷新成功而指标写入失败时, 两者
        # 一并回滚, 不会留下与当前内容不符的旧统计量。
        metrics.write_metrics(conn, row["id"], mvals)
    except Exception:
        conn.execute("ROLLBACK TO content_change")
        conn.execute("RELEASE content_change")
        raise
    conn.execute("RELEASE content_change")
    return "ok"


def mark_duplicates(conn) -> int:
    """精确重复(同 file_hash) + pHash 近重复(hamming<=8)，保留最大分辨率。

    幂等：每次调用先整体清空标记再全量重算，因此结果不依赖历史调用顺序，
    删除保留者后其余副本也能在下次调用中复活。
    """
    conn.execute("UPDATE photos SET is_dup=0, dup_of=NULL")
    # pass 1: exact
    dup_n = 0
    for (fh,) in conn.execute(
            "SELECT file_hash FROM photos WHERE file_hash IS NOT NULL "
            "GROUP BY file_hash HAVING COUNT(*)>1").fetchall():
        rows = conn.execute(
            "SELECT id, width*height AS px FROM photos WHERE file_hash=? "
            "ORDER BY px DESC, id ASC", (fh,)).fetchall()
        keeper = rows[0]["id"]
        for r in rows[1:]:
            conn.execute("UPDATE photos SET is_dup=1, dup_of=? WHERE id=?",
                         (keeper, r["id"]))
            dup_n += 1
    conn.commit()
    # pass 2: pHash near-dup（只看当前非重复的，numpy 分块海明距离）
    rows = conn.execute(
        "SELECT id, phash, width*height AS px FROM photos "
        "WHERE phash IS NOT NULL AND is_dup=0 ORDER BY id").fetchall()
    if len(rows) < 2:
        return dup_n
    ids = np.array([r["id"] for r in rows])
    px = np.array([r["px"] for r in rows])
    bits = np.array([[1.0 if c == "1" else 0.0 for c in
                      format(int(r["phash"], 16), "064b")] for r in rows],
                    dtype=np.float32)
    # 逐行 popcount 预算一次，块内广播复用：|A| + |B| - 2|A(交)B| 对任意
    # popcount 都等于真汉明距离；此前的 64 - 点积只数共同 1 位，在 0/1
    # 编码下与距离无关（等 popcount 时恒等于 32 + 距离/2，阈值 8 不可达）。
    pops = bits.sum(axis=1)
    marked: set[int] = set()      # 本轮已出局的行，等价于回查 is_dup=1
    pairs: list[tuple[int, int]] = []   # (keeper, loser)
    for i0 in range(0, len(ids), 512):
        dot = bits[i0:i0 + 512] @ bits.T               # (chunk, N) = |A(交)B|
        ham = pops[i0:i0 + 512, None] + pops[None, :] - 2.0 * dot
        for ri, row in enumerate(ham):
            a = int(ids[i0 + ri])
            if a in marked:
                continue                              # 已出局不再作为候选
            # 真汉明值同样以 <= 阈值 为判据；ids != a 排除自身配对
            # （自配对距离恒为 0，必须显式剔除），marked 排除已判重行。
            for j in np.where((row <= PHASH_DUP_HAMMING) & (ids != a))[0]:
                b = int(ids[j])
                if b in marked:
                    continue                          # 已经是重复了
                keeper, loser = (a, b) if px[i0 + ri] >= px[j] else (b, a)
                pairs.append((keeper, loser))
                marked.add(loser)
                if loser == a:
                    break                             # a 已出局，后续配对无意义
    if pairs:
        conn.executemany(
            "UPDATE photos SET is_dup=1, dup_of=? WHERE id=?", pairs)
        dup_n += len(pairs)
    conn.commit()
    return dup_n


def main() -> int:
    t0 = time.perf_counter()
    cfg.create_dirs()
    conn = db.connect()
    db.init_db(conn)

    files = sorted(p for p in cfg.INPUT_DIR.rglob("*") if p.is_file() and cfg.is_image(p))
    print(f"scan: {len(files)} file(s) under {cfg.INPUT_DIR}")
    n_ok = n_skip = n_err = 0
    for i, p in enumerate(files, 1):
        try:
            r = process_one(conn, p)
            n_ok += r == "ok"
            n_skip += r == "skip"
            if r.startswith("error"):
                n_err += 1
                print(f"  ERROR {p.name}: {r[6:]}")
        except Exception as e:
            n_err += 1
            print(f"  ERROR {p.name}: {e}")
            # 这里不能用 INSERT OR REPLACE: path 列有 UNIQUE 约束, OR REPLACE 在冲突时
            # 会先删除整行再插入, 该照片的 faces 会随外键级联删除, person_id 与
            # quality_score 等列一并归零。改用 UPSERT, 只在行已存在时刷新 error 与
            # updated_at, 保留 id、人脸与人工归属, 也不改动 processed_stage。
            conn.execute(
                """INSERT INTO photos(path, filename, ext, processed_stage, error)
                   VALUES(?,?,?,0,?)
                   ON CONFLICT(path) DO UPDATE SET
                     error=excluded.error,
                     updated_at=datetime('now')""",
                (str(p), p.name, p.suffix.lower(), str(e)[:500]))
        if i % cfg.BATCH_COMMIT == 0:
            conn.commit()
            print(f"  ...{i}/{len(files)}")
    conn.commit()

    dup_n = mark_duplicates(conn)
    print(f"\ndone in {time.perf_counter() - t0:.1f}s | "
          f"new={n_ok} skip={n_skip} error={n_err} dup-marked={dup_n}")
    print("stage counts:", db.stage_counts(conn))
    conn.close()
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
