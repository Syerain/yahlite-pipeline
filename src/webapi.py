"""WebUI 领域层: 业务函数 + 显式路由表 (纯逻辑, 不含任何 HTTP 对象)。

本模块是 webui.py 的领域层对端:
  - 全部函数只接收 sqlite3 连接与已解析的参数, 返回可序列化的 dict;
  - dispatch 只做路由与参数整理, 返回 (HTTP 状态码, 待序列化字典), 不捕获异常,
    异常由传输层 (webui.py) 统一转换成 500;
  - 每请求的连接生命周期由调用方负责, 本模块不持有模块级连接。

字段名、类型与语义的唯一依据是 docs/api-contract.md (重构期间冻结)。
读接口 (load_meta / photos_page / tags_index / tag_photos /
_verified_groups_full) 一律无副作用;
组编码的分配只发生在写入路径与维护命令 ensure_group_codes。
"""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

import config as cfg

import numpy as np
from sklearn.cluster import DBSCAN

SOLO_GID = -2                    # 特殊组别"独立组"的保留 id (photos.person_id)
IMAGE_MAX_BYTES = 64 * 1024 * 1024   # 原图单次读取上限 (64 MB), 超出由传输层回 413
PAGE_SIZE = 80                   # 列表接口每页照片数 (docs/api-contract.md)
TOP_TAGS_LIMIT = 3               # Photo.top_tags 至多返回的标签条数


def rand_group_name(conn) -> str:
    """G-{批次码}-{5位数字}; 批次码开发期固定 EE; 全量查重。"""
    for _ in range(200):
        num = str(random.randint(10 ** (cfg.GROUP_DIGITS - 1),
                                 10 ** cfg.GROUP_DIGITS - 1))
        name = "G-{}-{}".format(cfg.GROUP_BATCH, num)
        if not conn.execute("SELECT 1 FROM persons WHERE name=?", (name,)).fetchone():
            return name
    return "G-{}-{}".format(cfg.GROUP_BATCH, random.randint(
        10 ** (cfg.GROUP_DIGITS - 1), 10 ** cfg.GROUP_DIGITS - 1))


def migrate_legacy_group_names(conn) -> None:
    """旧 4 位编号 (G-1703) 统一升位为 G-EE-01703。幂等。"""
    conn.execute(
        "UPDATE persons SET name = 'G-' || ? || '-0' || substr(name, 3, 4) "
        "WHERE name GLOB 'G-[0-9][0-9][0-9][0-9]'", (cfg.GROUP_BATCH,))
    conn.commit()


def ensure_group_codes(conn) -> int:
    """为未命名的组分配组编码并写库, 返回本次分配的数量。

    调用点仅限写入路径与维护命令:
      - src/cluster_faces.py 的 do_cluster (重建 persons 行之后、commit 之前);
      - src/webui.py 的 --assign-codes 维护子命令。
    GET /api/state 不得调用本函数 (契约要求读接口无副作用)。
    """
    n = 0
    rows = conn.execute(
        "SELECT cluster_id, name FROM persons ORDER BY cluster_id").fetchall()
    for r in rows:
        if r["name"]:                   # 已有组编码, 保持原样
            continue
        conn.execute("UPDATE persons SET name=? WHERE cluster_id=?",
                     (rand_group_name(conn), r["cluster_id"]))
        n += 1
    if n:
        conn.commit()                   # 无分配则不触碰数据库
    return n


# 有效组号 gid 的唯一定义: 人工归属优先, 否则取该照片内出现次数最多、检测分最高的
# 人脸簇。load_meta 的统计、photos_page 的池筛选、sort_state 的池总数都以此为准,
# 不得在各处重写同一段 COALESCE 子查询。
_GID_EXPR = """COALESCE(p.person_id,
                  (SELECT f.cluster_id FROM faces f
                    WHERE f.photo_id = p.id AND f.cluster_id IS NOT NULL
                    GROUP BY f.cluster_id
                    ORDER BY COUNT(*) DESC, MAX(f.det_score) DESC LIMIT 1))"""

_PHOTO_INNER = f"""
        SELECT p.id, p.image_uid, p.filename, p.thumb_path,
               p.person_id, p.has_person, p.person_score, p.width, p.height,
               (SELECT COUNT(*) FROM faces f WHERE f.photo_id = p.id) AS n_faces,
               {_GID_EXPR} AS gid
        FROM photos p
    """


def _pool_where(pool: str) -> tuple:
    """把池名翻译为 WHERE 子句与参数。非下列关键字一律按组号处理。"""
    if pool == "grouped":
        # 跨组的聚合池, 口径与 stats.grouped 严格一致。
        return "gid IS NOT NULL AND gid != -2", []
    if pool == "solo":
        return "gid = -2", []
    if pool == "noise":
        return ("gid IS NULL AND (n_faces > 0 "
                "OR COALESCE(has_person, 0) = 1)"), []
    if pool == "nonperson":
        return ("gid IS NULL AND NOT (n_faces > 0 "
                "OR COALESCE(has_person, 0) = 1)"), []
    return "gid = ?", [int(pool)]


def pool_total(conn, pool: str) -> int:
    """只取某池的照片总数, 不读取明细。"""
    where, args = _pool_where(pool)
    return conn.execute(
        f"SELECT COUNT(*) FROM ({_PHOTO_INNER}) WHERE {where}", args).fetchone()[0]


def load_meta(conn) -> dict:
    """分组元信息 + 各池统计 (不含照片明细, 响应保持 KB 级)。

    本函数纯只读: 未命名的组按 name 为空字符串原样返回, 不在此处分配组编码,
    也不执行任何写语句或 commit。统计口径与 photos_page 一致: 有效组号 gid
    取"人工归属优先"的 COALESCE(photos.person_id, 多数人脸簇号)。
    """
    persons = []
    for r in conn.execute(
            "SELECT cluster_id, name, face_count, reviewed FROM persons "
            "ORDER BY cluster_id"):
        persons.append({"id": r["cluster_id"], "name": r["name"] or "",
                        "faces": r["face_count"],
                        "reviewed": bool(r["reviewed"])})
    inner = _PHOTO_INNER
    row = conn.execute(f"""
        SELECT COUNT(*) AS total,
          SUM(CASE WHEN gid IS NOT NULL AND gid != -2 THEN 1 ELSE 0 END) AS grouped,
          SUM(CASE WHEN gid IS NULL AND (n_faces > 0
               OR COALESCE(has_person, 0) = 1) THEN 1 ELSE 0 END) AS noise,
          SUM(CASE WHEN gid = -2 THEN 1 ELSE 0 END) AS solo,
          SUM(CASE WHEN gid IS NULL AND NOT (n_faces > 0
               OR COALESCE(has_person, 0) = 1) THEN 1 ELSE 0 END) AS nonperson
        FROM ({inner})
    """).fetchone()
    reviewed = conn.execute(
        "SELECT COUNT(*) FROM persons WHERE reviewed = 1").fetchone()[0]
    prev = {}
    for r in conn.execute(
            f"SELECT gid, thumb_path FROM ({inner}) "
            "WHERE thumb_path IS NOT NULL ORDER BY gid, id"):
        g = r["gid"]
        if g is not None and g not in prev:
            prev[g] = Path(r["thumb_path"]).name
    for p in persons:
        p["preview"] = prev.get(p["id"], "")
    stats = {"photos": row["total"], "grouped": row["grouped"] or 0,
             "noise": row["noise"] or 0, "solo": row["solo"] or 0,
             "nonperson": row["nonperson"] or 0, "reviewed": reviewed}
    return {"groups": persons, "stats": stats}


def _photo_dict(r) -> dict:
    """把 _PHOTO_INNER 的一行组装为 Photo 对象 (docs/api-contract.md)。

    字段名与顺序以契约为准。本函数是 photos_page 与 tag_photos 唯一的字段
    映射入口: 两个端点的 Photo 必须逐字段同构, 因此不得各自复制一份字典。
    top_tags 由调用方在批量查询后追加, 不在本函数内取数。
    """
    return {"uid": r["image_uid"] or "t" + str(r["id"]),
            "file": r["filename"],
            "thumb": Path(r["thumb_path"]).name if r["thumb_path"] else "",
            "faces": r["n_faces"], "score": r["person_score"],
            "w": r["width"], "h": r["height"]}


def _top_tags_map(conn, photo_ids) -> dict:
    """批量计算每张照片的 top_tags, 返回 {photo_id: [{label, score}, ...]}。

    取数只发一条 IN 查询, 命中行的分组、父标签抑制与截断均在 Python 侧完成,
    故一页照片无论如何张数都不会产生 N+1 次查询。候选集合的定义是
    photo_tags.hit = 1 且 tags.experimental = 0 的标签。父标签抑制按 key 判定:
    若某标签的 parent_key 与同一照片的另一候选标签的 key 相同, 说明父子在该
    照片上同时命中, 此时丢弃子标签, 只保留更抽象的父标签。结果按原始分数降序
    截取前 TOP_TAGS_LIMIT 条, 同分时按标签 id 升序以保证输出稳定; score 保留
    4 位小数。
    """
    if not photo_ids:
        return {}
    ph = ",".join("?" * len(photo_ids))
    rows = conn.execute(
        f"""SELECT pt.photo_id, t.id, t.key, t.label, t.parent_key, pt.score
            FROM photo_tags pt JOIN tags t ON t.id = pt.tag_id
            WHERE pt.photo_id IN ({ph}) AND pt.hit = 1 AND t.experimental = 0
            ORDER BY pt.photo_id, pt.score DESC, t.id""",
        list(photo_ids)).fetchall()
    grouped: dict = defaultdict(list)
    for r in rows:
        grouped[r["photo_id"]].append(r)
    out = {}
    for pid, items in grouped.items():
        keys = {r["key"] for r in items}
        kept = [r for r in items
                if not r["parent_key"] or r["parent_key"] not in keys]
        kept.sort(key=lambda r: (-r["score"], r["id"]))
        out[pid] = [{"label": r["label"], "score": round(r["score"], 4)}
                    for r in kept[:TOP_TAGS_LIMIT]]
    return out


def photos_page(conn, pool: str, page: int) -> dict:
    """按池分页返回照片明细 (每页 PAGE_SIZE 张, 响应 ~25KB 量级)。

    每张照片附 top_tags。照片行与标签各一条 SQL: 标签由 _top_tags_map 一次
    批量取回后按 photo_id 分组, 查询次数与页内张数无关。
    """
    where, args = _pool_where(pool)
    total = conn.execute(
        f"SELECT COUNT(*) FROM ({_PHOTO_INNER}) WHERE {where}", args).fetchone()[0]
    rows = conn.execute(
        f"SELECT * FROM ({_PHOTO_INNER}) WHERE {where} "
        "ORDER BY id LIMIT ? OFFSET ?",
        args + [PAGE_SIZE, page * PAGE_SIZE]).fetchall()
    top = _top_tags_map(conn, [r["id"] for r in rows])
    photos = []
    for r in rows:
        photo = _photo_dict(r)
        photo["top_tags"] = top.get(r["id"], [])
        photos.append(photo)
    return {"photos": photos, "total": total, "page": page}


def tags_index(conn) -> dict:
    """标签字典与命中统计 (GET /api/tags)。

    标签清单由一条 LEFT JOIN 聚合查询取得: 即使某标签在 photo_tags 中没有任何
    行, 也返回一行, total 为该标签在 photo_tags 中的行数, hits 为其中 hit = 1
    的行数。stats.photos 取 photos 表总行数; stats.tagged 取至少有一条 hit = 1
    的照片数, 同一照片命中多个标签只计一次。两个统计量与标签清单分开取数, 查询
    条数为常数, 不随标签数增长。
    """
    rows = conn.execute(
        """SELECT t.id, t.label, t.grp, t.kind, t.experimental, t.parent_key,
                  COUNT(pt.photo_id) AS total,
                  COALESCE(SUM(CASE WHEN pt.hit = 1 THEN 1 ELSE 0 END), 0) AS hits
           FROM tags t LEFT JOIN photo_tags pt ON pt.tag_id = t.id
           GROUP BY t.id
           ORDER BY t.id""").fetchall()
    tags = [{"id": r["id"], "label": r["label"], "grp": r["grp"],
             "kind": r["kind"], "experimental": bool(r["experimental"]),
             "parent_key": r["parent_key"], "hits": r["hits"],
             "total": r["total"]} for r in rows]
    stat = conn.execute(
        """SELECT (SELECT COUNT(*) FROM photos) AS photos,
                  (SELECT COUNT(DISTINCT photo_id) FROM photo_tags
                    WHERE hit = 1) AS tagged""").fetchone()
    return {"tags": tags,
            "stats": {"tags": len(tags), "photos": stat["photos"],
                      "tagged": stat["tagged"]}}


def tag_photos(conn, tag_id: int, page: int) -> dict | None:
    """按标签命中分页返回照片 (GET /api/tag_photos); 标签不存在时返回 None。

    行集复用 _PHOTO_INNER 与 _photo_dict, 与 photos_page 的字段口径完全一致,
    只在其上补一个 score: 本端点的 score 语义是 photo_tags.score (该标签对照片
    的相关度), 覆盖 photos_page 中 person_score 的同名字段。排序按该分数降序,
    同分时按 photo id 升序, 每页 PAGE_SIZE 张; total 为全库命中数, 不受分页
    影响。top_tags 与 photos_page 同样由 _top_tags_map 批量取回。
    """
    tag = conn.execute("SELECT id, label FROM tags WHERE id = ?",
                       (tag_id,)).fetchone()
    if tag is None:
        return None
    total = conn.execute(
        "SELECT COUNT(*) FROM photo_tags WHERE tag_id = ? AND hit = 1",
        (tag_id,)).fetchone()[0]
    rows = conn.execute(
        f"""SELECT q.*, pt.score AS tag_score
            FROM ({_PHOTO_INNER}) AS q
            JOIN photo_tags pt ON pt.photo_id = q.id
            WHERE pt.tag_id = ? AND pt.hit = 1
            ORDER BY pt.score DESC, q.id
            LIMIT ? OFFSET ?""",
        (tag_id, PAGE_SIZE, page * PAGE_SIZE)).fetchall()
    top = _top_tags_map(conn, [r["id"] for r in rows])
    photos = []
    for r in rows:
        photo = _photo_dict(r)
        photo["score"] = round(r["tag_score"], 4)
        photo["top_tags"] = top.get(r["id"], [])
        photos.append(photo)
    return {"photos": photos, "total": total, "page": page,
            "tag": {"id": tag["id"], "label": tag["label"]}}


def _noise_faces(conn):
    """合格(质量门槛)且未归属任何人物的人脸。"""
    return conn.execute(
        """SELECT f.id, f.photo_id, f.embedding, f.det_score, f.face_size
           FROM faces f
           WHERE f.cluster_id IS NULL AND f.det_score >= ?
             AND f.face_size >= ?
           ORDER BY f.id""",
        (cfg.DET_SCORE_MIN, cfg.FACE_MIN_PX)).fetchall()


def _verified_groups_full(conn):
    """已核查组(reviewed=1): 元数据 + 场景特征向量 + 人脸质心。"""
    rev = {r["cluster_id"]: (r["name"] or "#" + str(r["cluster_id"]))
           for r in conn.execute(
               "SELECT cluster_id, name FROM persons WHERE reviewed=1")}
    groups = []
    if not rev:
        return groups
    prows = conn.execute("""
        SELECT p.id, p.image_uid, p.thumb_path, p.scene_emb,
          COALESCE(p.person_id,
            (SELECT f.cluster_id FROM faces f WHERE f.photo_id = p.id
              AND f.cluster_id IS NOT NULL GROUP BY f.cluster_id
              ORDER BY COUNT(*) DESC, MAX(f.det_score) DESC LIMIT 1)) AS gid
        FROM photos p WHERE p.scene_emb IS NOT NULL
    """).fetchall()
    gsum, gcnt, gprev = {}, {}, {}
    for r in prows:
        gid = r["gid"]
        if gid is None or gid not in rev or r["scene_emb"] is None:
            continue
        e = np.frombuffer(r["scene_emb"], np.float16).astype(np.float32)
        acc = gsum.setdefault(gid, np.zeros_like(e))
        acc += e
        gcnt[gid] = gcnt.get(gid, 0) + 1
        if gid not in gprev and r["thumb_path"]:
            gprev[gid] = Path(r["thumb_path"]).name
    frows = conn.execute("""
        SELECT f.cluster_id, f.embedding FROM faces f
        JOIN persons pn ON pn.cluster_id = f.cluster_id
        WHERE pn.reviewed = 1 AND f.det_score >= ? AND f.face_size >= ?
    """, (cfg.DET_SCORE_MIN, cfg.FACE_MIN_PX)).fetchall()
    fc: dict = defaultdict(list)
    for f in frows:
        fc[f["cluster_id"]].append(np.frombuffer(f["embedding"], np.float32))
    fcent = {}
    for c, v in fc.items():
        m = np.vstack(v).mean(axis=0)
        n = np.linalg.norm(m)
        fcent[c] = m / n if n > 0 else m
    for gid, s in gsum.items():
        feat = s / gcnt[gid]
        n = np.linalg.norm(feat)
        if n > 0:
            feat = feat / n
        groups.append({"id": gid, "name": rev[gid], "members": gcnt[gid],
                       "preview": gprev.get(gid, ""), "feature": feat,
                       "fcent": fcent.get(gid)})
    return groups


def triage_suggest(conn, uids) -> dict:
    """分拣建议: 噪声照片 -> 已核查组 (人脸>=0.65 优先, 场景>=0.78 兜底)。"""
    uidset = set(uids)
    vgs = _verified_groups_full(conn)
    if not vgs:
        return {"suggestions": []}
    nf = _noise_faces(conn)
    fbyphoto: dict = defaultdict(list)
    for f in nf:
        fbyphoto[f["photo_id"]].append(
            np.frombuffer(f["embedding"], np.float32))
    prows = conn.execute("""
        SELECT p.id, p.image_uid, p.filename, p.scene_emb FROM photos p
        WHERE p.person_id IS NULL AND p.scene_emb IS NOT NULL
    """).fetchall()
    out = []
    for r in prows:
        if r["image_uid"] not in uidset:
            continue
        e = np.frombuffer(r["scene_emb"], np.float16).astype(np.float32)
        best = None
        for g in vgs:
            s_scene = float(g["feature"] @ e)
            s_face = -1.0
            for fe in fbyphoto.get(r["id"], []):
                fcen = g.get("fcent")
                if fcen is not None:
                    s_face = max(s_face, float(fcen @ fe))
            if s_face >= 0.65:
                cand = (s_face, g, "face")
            elif s_scene >= 0.78:
                cand = (s_scene, g, "scene")
            else:
                continue
            if best is None or cand[0] > best["score"]:
                best = {"uid": r["image_uid"], "file": r["filename"],
                        "gid": g["id"], "gname": g["name"],
                        "score": round(cand[0], 3), "via": cand[2]}
        if best:
            out.append(best)
    out.sort(key=lambda x: -x["score"])
    return {"suggestions": out}


def subdivide(conn, sim: float) -> dict:
    """细分提案: 对噪声合格脸做 DBSCAN 内部聚类, 产出候选子组。"""
    faces = _noise_faces(conn)
    if len(faces) < 3:
        return {"proposals": [], "noise_faces": len(faces)}
    E = np.vstack([np.frombuffer(f["embedding"], np.float32) for f in faces])
    labels = DBSCAN(eps=(2.0 - 2.0 * sim) ** 0.5, min_samples=2,
                    metric="euclidean", n_jobs=-1).fit_predict(E)
    tmap = {r["id"]: (Path(r["thumb_path"]).name if r["thumb_path"] else "")
            for r in conn.execute(
                "SELECT id, thumb_path FROM photos WHERE thumb_path IS NOT NULL")}
    uidmap = {r["id"]: (r["image_uid"] or "")
              for r in conn.execute("SELECT id, image_uid FROM photos")}
    props = []
    for sub in sorted({int(x) for x in labels} - {-1}):
        idx = [i for i, l in enumerate(labels) if int(l) == sub]
        if len(idx) < 2:
            continue
        face_ids = [faces[i]["id"] for i in idx]
        pids = sorted({faces[i]["photo_id"] for i in idx})
        uids = [uidmap.get(p, "") for p in pids]
        uids = [u for u in uids if u]
        # 契约规定 thumbs 不含空串: 无缩略图的照片直接略过, 由前端按实际数量自适应宽度。
        thumbs = [t for t in (tmap.get(p, "") for p in pids) if t][:6]
        props.append({"face_ids": face_ids, "uids": uids,
                      "n_faces": len(idx), "n_photos": len(pids),
                      "thumbs": thumbs})
    props.sort(key=lambda p: -p["n_faces"])
    return {"proposals": props, "noise_faces": len(faces)}


def accept_subgroups(conn, groups) -> dict:
    """接受细分提案: 每组人脸建新人物(随机码), 全员同簇的照片同步归属。"""
    created = []
    nxt = max(conn.execute("SELECT COALESCE(MAX(cluster_id),0) FROM faces")
              .fetchone()[0],
              conn.execute("SELECT COALESCE(MAX(cluster_id),0) FROM persons")
              .fetchone()[0])
    for g in groups:
        fids = [int(x) for x in g.get("face_ids", [])]
        if not fids:
            continue
        nxt += 1
        cid = nxt
        name = rand_group_name(conn)
        ph = ",".join("?" * len(fids))
        rows = conn.execute(
            f"""SELECT id, embedding, det_score, face_size, photo_id
                FROM faces WHERE id IN ({ph})""", fids).fetchall()
        if not rows:
            continue
        E = np.vstack([np.frombuffer(r["embedding"], np.float32)
                       for r in rows])
        cent = E.mean(axis=0)
        cent = cent / (np.linalg.norm(cent) + 1e-9)
        rep = max(rows, key=lambda m: (m["det_score"], m["face_size"]))
        conn.execute(
            """INSERT INTO persons(cluster_id, name, rep_face_id, face_count,
                 centroid, updated_at)
               VALUES(?,?,?,?,?,datetime('now'))""",
            (cid, name, rep["id"], len(rows),
             cent.astype(np.float32).tobytes()))
        pids = set()
        for r in rows:
            conn.execute("UPDATE faces SET cluster_id=? WHERE id=?",
                         (cid, r["id"]))
            pids.add(r["photo_id"])
        for pid in pids:
            tot = conn.execute(
                "SELECT COUNT(*) FROM faces WHERE photo_id=?",
                (pid,)).fetchone()[0]
            inc = conn.execute(
                "SELECT COUNT(*) FROM faces WHERE photo_id=? AND cluster_id=?",
                (pid, cid)).fetchone()[0]
            if inc == tot:
                conn.execute(
                    "UPDATE photos SET person_id=? WHERE id=?", (cid, pid))
        created.append({"id": cid, "name": name, "faces": len(rows)})
    conn.commit()
    return {"ok": True, "created": created}


def recommend_groups(conn, uids) -> dict:
    """按组特征(成员照片场景向量均值)为所选照片推荐 top-3 目标组。

    组特征在每次调用时按当前内容重算，即'内容状态更新时的抽象量化'。
    所选照片已全部归属的组不参与推荐。
    """
    uidset = set(uids)
    rows = conn.execute("""
        SELECT p.id, p.image_uid, p.scene_emb, p.person_id,
               (SELECT f.cluster_id FROM faces f
                 WHERE f.photo_id = p.id AND f.cluster_id IS NOT NULL
                 GROUP BY f.cluster_id
                 ORDER BY COUNT(*) DESC, MAX(f.det_score) DESC LIMIT 1) AS maj
        FROM photos p WHERE p.scene_emb IS NOT NULL
    """).fetchall()
    names = {r["cluster_id"]: (r["name"] or "")
             for r in conn.execute("SELECT cluster_id, name FROM persons")}
    sel, gsum, gcnt, g_uids = [], {}, {}, {}
    for r in rows:
        if r["scene_emb"] is None:
            continue
        e = np.frombuffer(r["scene_emb"], dtype=np.float16).astype(np.float32)
        gid = r["person_id"] if r["person_id"] is not None else r["maj"]
        grouped = gid is not None and gid in names
        if r["image_uid"] in uidset:
            sel.append(e)
        if grouped:
            acc = gsum.setdefault(gid, np.zeros_like(e))
            acc += e
            gcnt[gid] = gcnt.get(gid, 0) + 1
            g_uids.setdefault(gid, set()).add(r["image_uid"])
    if not sel:
        return {"recs": []}
    feat = np.vstack(sel).mean(axis=0)
    n = np.linalg.norm(feat)
    if n > 0:
        feat = feat / n
    recs = []
    for gid, acc in gsum.items():
        c = gcnt[gid]
        if g_uids.get(gid, set()) >= uidset:
            continue          # 所选照片已全部在该组
        gf = acc / c
        nf = np.linalg.norm(gf)
        if nf == 0:
            continue
        gf = gf / nf
        recs.append({"id": gid,
                     "name": names.get(gid) or "#" + str(gid),
                     "sim": round(float(feat @ gf), 3)})
    recs.sort(key=lambda x: -x["sim"])
    return {"recs": recs[:3]}


def split_group(conn, gid: int, sim: float) -> dict:
    """混合簇拆分: 对组内人脸做严格阈值重聚类(ms=2), 每个子簇建新人物。

    拆分噪声脸保留在原组(原组名与人设不变); 各照片归属按其脸的多数最终簇。
    """
    # face_size 必须取出: 代表脸按 (det_score, face_size) 取最大值, 缺列会在
    # sqlite3.Row 上抛 IndexError。原实现漏了这一列, 使拆分接口对任何含三张以上
    # 人脸的组必然失败。
    faces = conn.execute(
        "SELECT id, photo_id, embedding, det_score, face_size FROM faces "
        "WHERE cluster_id=?", (gid,)).fetchall()
    if len(faces) < 3:
        return {"ok": False, "error": "组内合格脸不足 3 张"}
    E = np.vstack([np.frombuffer(f["embedding"], dtype=np.float32)
                   for f in faces])
    eps = (2.0 - 2.0 * sim) ** 0.5
    labels = DBSCAN(eps=eps, min_samples=2,
                    metric="euclidean", n_jobs=-1).fit_predict(E)
    subs = sorted({int(x) for x in labels} - {-1})
    photo_ids = list({f["photo_id"] for f in faces})

    nxt = max(conn.execute("SELECT COALESCE(MAX(cluster_id),0) FROM faces")
              .fetchone()[0],
              conn.execute("SELECT COALESCE(MAX(cluster_id),0) FROM persons")
              .fetchone()[0])
    new_groups = []
    for sub in subs:
        nxt += 1
        cid = nxt
        mem_idx = [i for i, l in enumerate(labels) if int(l) == sub]
        name = rand_group_name(conn)
        cent = E[mem_idx].mean(axis=0)
        cent = cent / (np.linalg.norm(cent) + 1e-9)
        members = [faces[i] for i in mem_idx]
        rep = max(members, key=lambda m: (m["det_score"], m["face_size"]))
        conn.execute(
            """INSERT INTO persons(cluster_id, name, rep_face_id, face_count,
                 centroid, updated_at)
               VALUES(?,?,?,?,?,datetime('now'))""",
            (cid, name, rep["id"], len(members),
             cent.astype(np.float32).tobytes()))
        for i in mem_idx:
            conn.execute("UPDATE faces SET cluster_id=? WHERE id=?",
                         (cid, faces[i]["id"]))
        new_groups.append({"id": cid, "name": name, "faces": len(members)})

    # 各照片归属: 其脸的多数最终簇(拆分噪声脸视为留在原组)
    for pid in photo_ids:
        fl = conn.execute(
            "SELECT cluster_id FROM faces WHERE photo_id=?", (pid,)).fetchall()
        cnt: dict = {}
        for f in fl:
            c = f["cluster_id"] if f["cluster_id"] is not None else gid
            cnt[c] = cnt.get(c, 0) + 1
        best = max(cnt, key=cnt.get)
        conn.execute("UPDATE photos SET person_id=? WHERE id=?", (best, pid))

    # 原组维护: 若已无脸则删行, 否则更新计数
    rem = conn.execute("SELECT COUNT(*) FROM faces WHERE cluster_id=?",
                       (gid,)).fetchone()[0]
    if rem == 0:
        conn.execute("DELETE FROM persons WHERE cluster_id=?", (gid,))
    else:
        conn.execute("UPDATE persons SET face_count=?, updated_at=datetime('now') "
                     "WHERE cluster_id=?", (rem, gid))

    conn.commit()
    return {"ok": True, "new_groups": new_groups,
            "residual": rem, "total_faces": len(faces)}


def image_file(conn, uid: str):
    """按 image_uid 反查原图路径; 未登记或文件缺失返回 None。

    本函数只解析路径, 不读取内容: 读取与分块写出属于传输层,
    由 webui.py 依据 IMAGE_MAX_BYTES 判定上限并在超限时回 413。
    """
    if not uid:
        return None
    r = conn.execute("SELECT path FROM photos WHERE image_uid=?", (uid,)).fetchone()
    f = Path(r["path"]) if r and r["path"] else None
    return f if f is not None and f.is_file() else None


def export_assignments(conn, path: Path) -> int:
    """导出人工分组快照: image_uid -> 组 (含机器组来源标记), 可备份/迁移。"""
    rows = conn.execute("""
        SELECT p.image_uid, p.filename, p.person_id,
               pn.name AS gname,
               (SELECT f.cluster_id FROM faces f
                 WHERE f.photo_id = p.id AND f.cluster_id IS NOT NULL
                 GROUP BY f.cluster_id
                 ORDER BY COUNT(*) DESC, MAX(f.det_score) DESC LIMIT 1) AS maj
        FROM photos p LEFT JOIN persons pn ON pn.cluster_id = p.person_id
        ORDER BY p.id
    """).fetchall()
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["image_uid", "filename", "group_id", "group_name", "source"])
        for r in rows:
            if r["person_id"] is not None:
                src, gid, gname = "manual", r["person_id"], r["gname"] or ""
            elif r["maj"] is not None:
                src, gid, gname = "machine", r["maj"], ""
            else:
                src, gid, gname = "unassigned", "", ""
            w.writerow([r["image_uid"] or "", r["filename"], gid, gname, src])
    print(f"exported {len(rows)} row(s) -> {path}")
    return 0


def import_assignments(conn, path: Path) -> int:
    """按 image_uid 恢复人工分组: 组按 group_name 重建/复用, 与组id重编号无关。"""
    n = miss = 0
    cache: dict = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row.get("source") != "manual":
                continue
            uid, gname = (row.get("image_uid") or "").strip(), \
                (row.get("group_name") or "").strip()
            if not uid or not gname:
                continue
            if gname not in cache:
                prow = conn.execute(
                    "SELECT cluster_id FROM persons WHERE name=?",
                    (gname,)).fetchone()
                if prow:
                    cache[gname] = prow["cluster_id"]
                else:
                    nxt = max(
                        conn.execute("SELECT COALESCE(MAX(cluster_id),0) "
                                     "FROM persons").fetchone()[0],
                        conn.execute("SELECT COALESCE(MAX(cluster_id),0) "
                                     "FROM faces").fetchone()[0]) + 1
                    conn.execute(
                        "INSERT INTO persons(cluster_id, name, face_count, "
                        "updated_at) VALUES(?,?,0,datetime('now'))",
                        (nxt, gname))
                    cache[gname] = nxt
            cur = conn.execute("UPDATE photos SET person_id=? WHERE image_uid=?",
                               (cache[gname], uid))
            n += cur.rowcount
            if cur.rowcount == 0:
                miss += 1
    conn.commit()
    print(f"imported {n} manual assignment(s) (unmatched uid: {miss})")
    return 0


def checkpoint(conn) -> None:
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.commit()


# ---------- 写入接口的领域实现 ----------

def _next_cluster_id(conn) -> int:
    """新组号 = persons 与 faces 两侧最大 cluster_id 加一 (契约 /api/new_group)。"""
    return max(
        conn.execute("SELECT COALESCE(MAX(cluster_id),0) FROM persons")
        .fetchone()[0],
        conn.execute("SELECT COALESCE(MAX(cluster_id),0) FROM faces")
        .fetchone()[0]) + 1


def move_photos(conn, uids, target) -> dict:
    """把照片移动到目标池或组: 只改 photos.person_id, 不动 faces.cluster_id。"""
    uids = [str(u) for u in uids]
    if target == "solo":
        pid = SOLO_GID
    elif target in ("noise", None):
        pid = None
    else:
        pid = int(target)
    if uids:
        ph = ",".join("?" * len(uids))
        conn.execute(
            f"UPDATE photos SET person_id=? WHERE image_uid IN ({ph})",
            [pid] + uids)
        conn.commit()
    return {"ok": True, "moved": len(uids)}


def rename_group(conn, gid: int, name: str) -> dict:
    """重命名组; 空名字按空字符串写入, 前端以 #<id> 兜底显示。"""
    conn.execute("UPDATE persons SET name=? WHERE cluster_id=?",
                 (str(name or "").strip(), gid))
    conn.commit()
    return {"ok": True}


def confirm_group(conn, gid: int, reviewed: bool) -> dict:
    """标记组的人工核查状态。"""
    conn.execute("UPDATE persons SET reviewed=?, "
                 "updated_at=datetime('now') WHERE cluster_id=?",
                 (1 if reviewed else 0, gid))
    conn.commit()
    return {"ok": True}


def del_group(conn, gid: int) -> dict:
    """删除组: 清 faces.cluster_id、清 photos.person_id、删 persons 行。"""
    conn.execute("UPDATE faces SET cluster_id=NULL WHERE cluster_id=?", (gid,))
    conn.execute("UPDATE photos SET person_id=NULL WHERE person_id=?", (gid,))
    conn.execute("DELETE FROM persons WHERE cluster_id=?", (gid,))
    conn.commit()
    return {"ok": True}


def new_group(conn, name=None) -> dict:
    """新建空组; name 缺省时由后端生成组编码 (写入路径, 允许分配编码)。"""
    name = (name or rand_group_name(conn)).strip()
    nxt = _next_cluster_id(conn)
    conn.execute(
        "INSERT INTO persons(cluster_id, name, face_count, updated_at) "
        "VALUES(?,?,0,datetime('now'))", (nxt, name))
    conn.commit()
    return {"ok": True, "id": nxt, "name": name}


# ---------- 路由表与分发 ----------
# 全部端点在 ROUTES 中一眼可见: 键为 (方法, 路径), 值为接收 (conn, query, body)
# 并返回 (状态码, 待序列化字典) 的处理函数。新增端点只需在表里加一行。

def _q(query, key, default=None):
    """取查询参数的第一个值; 兼容 {k: [v]} 与 {k: v} 两种形态。"""
    if not query:
        return default
    v = query.get(key, default)
    if isinstance(v, (list, tuple)):
        return v[0] if v else default
    return default if v is None else v


def _api_state(conn, query, body):
    """GET /api/state: 只读的分组元信息与各池统计。"""
    return 200, load_meta(conn)


def _api_photos(conn, query, body):
    """GET /api/photos: 按 pool 与 page 分页返回照片明细。"""
    pool = str(_q(query, "pool", "noise"))
    page = int(_q(query, "page", "0"))
    return 200, photos_page(conn, pool, page)


def _api_tags(conn, query, body):
    """GET /api/tags: 标签字典与命中统计 (只读)。"""
    return 200, tags_index(conn)


def _api_tag_photos(conn, query, body):
    """GET /api/tag_photos: 按标签 id 与分页序号返回命中照片 (只读)。

    tag 缺失、空白或不是十进制整数时回 400; 标签不存在时回 404。参数校验在
    本层完成并随返回值给出状态码, 不依赖传输层捕获异常。
    """
    raw = _q(query, "tag")
    if raw is None or str(raw).strip() == "":
        return 400, {"error": "missing tag parameter"}
    try:
        tag_id = int(str(raw).strip())
    except ValueError:
        return 400, {"error": "tag parameter must be an integer"}
    page = int(_q(query, "page", "0"))
    payload = tag_photos(conn, tag_id, page)
    if payload is None:
        return 404, {"error": "tag not found"}
    return 200, payload


def _api_sort_state(conn, query, body):
    """GET /api/sort_state: 机械分拣工作台的只读快照。

    不返回照片明细。照片统一由 /api/photos?pool=noise 分页获取, 因为此处若只给出
    首页 80 张却不带分页信息, 调用方会误以为拿到了全部噪声照片。
    """
    vgs = [{"id": g["id"], "name": g["name"], "members": g["members"],
            "preview": g["preview"]} for g in _verified_groups_full(conn)]
    return 200, {"noise_total": pool_total(conn, "noise"), "groups": vgs}


def _api_rand_name(conn, query, body):
    """GET /api/rand_name: 生成一个未被占用的组编码 (只读, 不落库)。"""
    return 200, {"name": rand_group_name(conn)}


def _api_move(conn, query, body):
    """POST /api/move: 移动照片到目标池或组。"""
    return 200, move_photos(conn, body.get("uids", []), body.get("target"))


def _api_split(conn, query, body):
    """POST /api/split: 按更严格的相似度拆分一个组。"""
    return 200, split_group(conn, int(body["gid"]), float(body.get("sim", 0.75)))


def _api_confirm(conn, query, body):
    """POST /api/confirm: 设置组的核查状态。"""
    return 200, confirm_group(conn, int(body["id"]), bool(body.get("reviewed")))


def _api_del_group(conn, query, body):
    """POST /api/del_group: 删除一个组。"""
    return 200, del_group(conn, int(body["id"]))


def _api_triage_suggest(conn, query, body):
    """POST /api/triage_suggest: 为噪声照片给出归组建议。"""
    return 200, triage_suggest(conn, [str(u) for u in body.get("uids", [])])


def _api_subdivide(conn, query, body):
    """POST /api/subdivide: 产出噪声池的内部聚类提案 (不写库)。"""
    return 200, subdivide(conn, float(body.get("sim", 0.65)))


def _api_accept_subgroups(conn, query, body):
    """POST /api/accept_subgroups: 接受提案, 每组人脸新建一个组。"""
    return 200, accept_subgroups(conn, body.get("groups", []))


def _api_recommend(conn, query, body):
    """POST /api/recommend: 推荐最相似的三个组。"""
    return 200, recommend_groups(conn, [str(u) for u in body.get("uids", [])])


def _api_rename(conn, query, body):
    """POST /api/rename: 重命名组。"""
    return 200, rename_group(conn, int(body["id"]), body.get("name", ""))


def _api_new_group(conn, query, body):
    """POST /api/new_group: 新建空组, name 可省略。"""
    return 200, new_group(conn, body.get("name"))


ROUTES = {
    ("GET", "/api/state"): _api_state,
    ("GET", "/api/photos"): _api_photos,
    ("GET", "/api/tags"): _api_tags,
    ("GET", "/api/tag_photos"): _api_tag_photos,
    ("GET", "/api/sort_state"): _api_sort_state,
    ("GET", "/api/rand_name"): _api_rand_name,
    ("POST", "/api/move"): _api_move,
    ("POST", "/api/split"): _api_split,
    ("POST", "/api/confirm"): _api_confirm,
    ("POST", "/api/del_group"): _api_del_group,
    ("POST", "/api/triage_suggest"): _api_triage_suggest,
    ("POST", "/api/subdivide"): _api_subdivide,
    ("POST", "/api/accept_subgroups"): _api_accept_subgroups,
    ("POST", "/api/recommend"): _api_recommend,
    ("POST", "/api/rename"): _api_rename,
    ("POST", "/api/new_group"): _api_new_group,
}

# 已登记路径集合: 用于把"方法不对" (405) 与"路径不存在" (404) 区分开。
ROUTE_PATHS = frozenset(path for _, path in ROUTES)


def dispatch(conn, method: str, path: str, query: dict,
             body: dict) -> tuple[int, dict]:
    """把一条 /api 请求分派到领域函数, 返回 (状态码, 待序列化字典)。

    只处理 /api 前缀: 其他路径一律 (404, {"error": "not found"})。
    本函数不捕获异常, 也不做序列化与日志; 这两件事属于传输层。
    """
    if not path.startswith("/api"):
        return 404, {"error": "not found"}
    handler = ROUTES.get((method.upper(), path))
    if handler is not None:
        return handler(conn, query or {}, body or {})
    if path in ROUTE_PATHS:
        return 405, {"error": "method not allowed"}
    return 404, {"error": "not found"}
