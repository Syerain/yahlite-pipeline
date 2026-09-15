"""Stage 3: two-pass face clustering + HTML review page + naming.

Modes:
    python src/cluster_faces.py                  # recluster (DB only, no artifacts)
    python src/cluster_faces.py --review         # rebuild review page + crops + person_map
    python src/cluster_faces.py --scan           # threshold sweep (read-only)
    python src/cluster_faces.py --apply person_map.csv   # write names into persons
    python src/cluster_faces.py --claim 小明 12,13,40    # manual claim noise faces

CLI 只暴露校准灵活项，其余参数固化在 config.py：
    --sim 0.55           聚类相似度阈值（校准主旋钮）
    --sims 0.5,0.6,0.7   --scan 的自定义扫描列表
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import sys
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import config as cfg
import db
import scene

import numpy as np
from PIL import Image
from sklearn.cluster import DBSCAN


def load_qualifying(conn):
    """所有达到质量门槛的脸（无论是否已聚类），供全量重聚。"""
    rows = conn.execute(
        """SELECT f.id, f.photo_id, f.bbox, f.det_score, f.face_size, f.embedding,
                  f.age, f.gender, p.filename, p.width, p.height, p.thumb_path
           FROM faces f JOIN photos p ON p.id = f.photo_id
           WHERE f.det_score >= ? AND f.face_size >= ?""",
        (cfg.DET_SCORE_MIN, cfg.FACE_MIN_PX)).fetchall()
    if not rows:
        return rows, np.zeros((0, cfg.EMBED_DIM), np.float32)
    embs = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    return rows, embs


def renumber(labels: np.ndarray) -> np.ndarray:
    ids = sorted({int(x) for x in labels} - {-1})
    mapping = {c: i + 1 for i, c in enumerate(ids)}
    return np.array([mapping.get(int(x), -1) for x in labels], dtype=int)


def cluster_once(embs: np.ndarray, sim: float, min_samples: int,
                 merge_sim: float) -> np.ndarray:
    """Pass1: DBSCAN on L2-normalized vectors; Pass2: centroid merge."""
    eps = (2.0 - 2.0 * sim) ** 0.5
    labels = DBSCAN(eps=eps, min_samples=min_samples,
                    metric="euclidean", n_jobs=-1).fit_predict(embs)
    cids = sorted({int(x) for x in labels} - {-1})
    if len(cids) >= 2:
        # 平均链接：簇间平均成对相似度（行和精确计算；抗链式合并优于质心单链）
        sums = {c: embs[labels == c].sum(axis=0) for c in cids}
        cnts = {c: int((labels == c).sum()) for c in cids}
        parent = list(range(len(cids)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                a, b = cids[i], cids[j]
                mean_sim = float(sums[a] @ sums[b] / (cnts[a] * cnts[b]))
                if mean_sim >= merge_sim:
                    parent[find(i)] = find(j)
        root_min = {}
        for i, c in enumerate(cids):
            r = find(i)
            root_min[r] = min(root_min.get(r, c), c)
        remap = {c: root_min[find(i)] for i, c in enumerate(cids)}
        labels = np.array([remap.get(int(x), -1) for x in labels], dtype=int)
    return renumber(labels)


def scan(embs: np.ndarray, sims) -> None:
    print(f"--scan: {len(embs)} faces, min_samples={cfg.DBSCAN_MIN_SAMPLES}")
    for sim in sims:
        labels = cluster_once(embs, sim, cfg.DBSCAN_MIN_SAMPLES, cfg.MERGE_SIM)
        ks = sorted({int(x) for x in labels} - {-1})
        noise = int((labels == -1).sum())
        sizes = [int((labels == k).sum()) for k in ks]
        print(f"  sim>={sim:.2f} | clusters={len(ks):3d} | "
              f"noise={noise:4d} ({noise / len(labels):4.0%}) | "
              f"sizes={sorted(sizes, reverse=True)}")


def load_gt(path: Path):
    gt = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if not row or row[0].strip().lower() in ("gt_person", "person"):
                continue
            if len(row) < 4:
                continue
            gt.append((row[0].strip(), row[1].strip(),
                       float(row[2]), float(row[3])))
    return gt


def match_gt(rows, gt):
    """按 (filename, det_score, face_size) 最近邻匹配 GT 行到 faces 行。"""
    m: dict = {}
    unmatched = list(gt)
    for person, fn, score, size in gt:
        best, best_d = None, None
        for i, r in enumerate(rows):
            if i in m or r["filename"] != fn:
                continue
            d = abs(r["det_score"] - score) + abs(r["face_size"] - size) / 100.0
            if best_d is None or d < best_d:
                best_d, best = d, i
        if (best is not None
                and abs(rows[best]["det_score"] - score) <= 0.02
                and abs(rows[best]["face_size"] - size) <= 3.0):
            m[best] = person
            unmatched = [u for u in unmatched
                         if not (u[1] == fn and u[2] == score and u[3] == size)]
    return m, unmatched


def report_pairs(m: dict, labels: np.ndarray) -> None:
    idx = sorted(m)
    pos = pred = inter = 0
    for a, b in combinations(idx, 2):
        same_gt = m[a] == m[b]
        la, lb = int(labels[a]), int(labels[b])
        same_pred = la != -1 and la == lb
        pos += same_gt
        pred += same_pred
        inter += same_gt and same_pred
    prec = inter / pred if pred else 0.0
    rec = inter / pos if pos else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    spread: dict = defaultdict(set)
    for i in idx:
        if int(labels[i]) != -1:
            spread[m[i]].add(int(labels[i]))
    avg = sum(len(v) for v in spread.values()) / max(1, len(spread))
    print(f"P={prec:.3f} R={rec:.3f} F1={f1:.3f} | "
          f"分裂度={avg:.1f} (每GT人物平均横跨簇数, 越接近1越好)")


def evaluate_gt(conn, gt_path: Path, sims, attach_sim: float,
                pair_sim: float) -> int:
    rows, embs = load_qualifying(conn)
    gt = load_gt(gt_path)
    m, unmatched = match_gt(rows, gt)
    print(f"[eval] matched {len(m)}/{len(gt)} GT rows "
          f"(qualifying faces: {len(rows)})")
    for person, fn, score, size in unmatched[:10]:
        print(f"    unmatched: {person} {fn} {score}/{size}")
    if len(m) < 2:
        print("[eval] not enough matched GT rows")
        return 1
    genders = [r["gender"] for r in rows]
    for sim in sims:
        labels = cluster_once(embs, sim, cfg.DBSCAN_MIN_SAMPLES, cfg.MERGE_SIM)
        attach_noise(embs, labels, attach_sim, genders)
        scene.scene_attach(conn, labels, rows)
        scene.scene_pair(conn, labels, rows, pair_sim)
        print(f"  sim>={sim:.2f} attach>={attach_sim} | ", end="")
        report_pairs(m, labels)
    return 0


def save_crops(rows) -> None:
    """从缩略图按 bbox 裁出人脸小图 data/faces/<face_id>.jpg（复核页用）。"""
    cfg.FACES_DIR.mkdir(parents=True, exist_ok=True)
    for r in rows:
        out = cfg.FACES_DIR / f"{r['id']}.jpg"
        if out.exists() or not r["thumb_path"]:
            continue
        tw = Image.open(r["thumb_path"])
        sx = tw.width / max(1, r["width"])
        sy = tw.height / max(1, r["height"])
        x1, y1, x2, y2 = (float(v) for v in json.loads(r["bbox"]))
        mx, my = (x2 - x1) * 0.2, (y2 - y1) * 0.2
        box = (max(0, int((x1 - mx) * sx)), max(0, int((y1 - my) * sy)),
               min(tw.width, int((x2 + mx) * sx)),
               min(tw.height, int((y2 + my) * sy)))
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        tw.crop(box).save(str(out), "JPEG", quality=90)


def attach_noise(embs: np.ndarray, labels: np.ndarray, attach_sim: float,
                 genders=None) -> int:
    """两阶段第二段：把噪声脸吸附到平均相似度达标的簇。

    - 平均链接（对簇内全体成员求均值），单点巧合无法吸附;
    - 性别强反证：脸的性别与簇内多数性别明确不同 => 跳过;
    - attach_sim <= 0 表示关闭。
    返回吸附张数。
    """
    if not attach_sim or attach_sim <= 0:
        return 0
    noise_idx = np.where(labels == -1)[0]
    cids = sorted({int(x) for x in labels} - {-1})
    if not len(noise_idx) or not cids:
        return 0
    n = 0
    for i in noise_idx:
        best_c, best_s = None, -1.0
        for c in cids:
            idxs = np.where(labels == c)[0]
            if genders is not None:
                gme = genders[i]
                cnt: dict = {}
                for j in idxs:
                    g = genders[j]
                    if g:
                        cnt[g] = cnt.get(g, 0) + 1
                gmaj = max(cnt, key=cnt.get) if cnt else None
                if gme and gmaj and gme != gmaj:
                    continue
            s = float(embs[idxs].mean(axis=0) @ embs[i])
            if s > best_s:
                best_c, best_s = c, s
        if best_c is not None and best_s >= attach_sim:
            labels[i] = best_c
            n += 1
    return n


def min_pair_sim(embs: np.ndarray, idxs) -> float:
    m = embs[idxs]
    if len(m) < 2:
        return 1.0
    return float((m @ m.T).min())


def do_cluster(conn, sim: float, attach_sim: float, pair_sim: float) -> int:
    rows, embs = load_qualifying(conn)
    print(f"qualifying faces: {len(rows)}")
    if len(rows) < 2:
        print("not enough faces to cluster")
        return 1
    t0 = time.perf_counter()
    labels = cluster_once(embs, sim, cfg.DBSCAN_MIN_SAMPLES, cfg.MERGE_SIM)
    n_attach = attach_noise(embs, labels, attach_sim,
                            [r["gender"] for r in rows])
    n_scene = scene.scene_attach(conn, labels, rows)
    n_pair = scene.scene_pair(conn, labels, rows, pair_sim)

    # 幂等重聚：清掉旧结果
    conn.execute("UPDATE faces SET cluster_id=NULL")
    conn.execute("DELETE FROM persons")

    by_cluster: dict = {}
    n_noise = 0
    for i, (r, lab) in enumerate(zip(rows, labels)):
        lab = int(lab)
        if lab == -1:
            n_noise += 1
            continue
        conn.execute("UPDATE faces SET cluster_id=? WHERE id=?", (lab, r["id"]))
        by_cluster.setdefault(lab, []).append((i, r))

    for cid, members in sorted(by_cluster.items()):
        idxs = [i for i, _ in members]
        cent = embs[idxs].mean(axis=0)
        cent = cent / (np.linalg.norm(cent) + 1e-9)
        rep = max((r for _, r in members),
                  key=lambda m: (m["det_score"], m["face_size"]))
        conn.execute(
            """INSERT INTO persons(cluster_id, rep_face_id, face_count,
                 centroid, updated_at) VALUES(?,?,?,?,datetime('now'))""",
            (cid, rep["id"], len(members), cent.astype(np.float32).tobytes()))
    conn.commit()

    weak = {cid: min_pair_sim(embs, [i for i, _ in members])
            for cid, members in by_cluster.items()}
    bad = {c: round(v, 3) for c, v in weak.items() if v < cfg.WEAK_LINK_SIM}
    if bad:
        print(f"  weak-link clusters (min pairwise < {cfg.WEAK_LINK_SIM}): {bad}")

    print(f"clustered in {time.perf_counter() - t0:.1f}s | "
          f"persons={len(by_cluster)} noise={n_noise} "
          f"({n_noise / len(rows):.0%}) | sim>={sim} "
          f"merge>={cfg.MERGE_SIM} min_samples={cfg.DBSCAN_MIN_SAMPLES} "
          f"attach>={attach_sim} ({n_attach} 脸吸附 + {n_scene} 套图归簇 "
          f"+ {n_pair} 配对新建)")
    print("next: python src/cluster_faces.py --review   # 生成复核页/裁剪图/命名表")
    return 0


def face_cells(faces) -> list:
    cells = []
    for f in faces:
        cap = (f"#{f['id']} {html.escape(str(f['filename']))}<br>"
               f"score {f['det_score']:.2f} / {f['face_size']:.0f}px"
               + (f" / {f['gender']} {f['age']:.0f}"
                  if f["age"] is not None else ""))
        cells.append(
            f'<div class="card"><img src="faces/{f["id"]}.jpg" loading="lazy">'
            f'<div class="cap">{cap}</div></div>')
    return cells


def write_review(conn) -> None:
    faces = conn.execute(
        """SELECT f.id, f.cluster_id, f.det_score, f.face_size, f.age, f.gender,
                  p.filename, p.thumb_path, p.width, p.height, f.bbox
           FROM faces f JOIN photos p ON p.id = f.photo_id
           WHERE f.det_score>=? AND f.face_size>=?""",
        (cfg.DET_SCORE_MIN, cfg.FACE_MIN_PX)).fetchall()
    save_crops(faces)
    names = {r["cluster_id"]: r["name"]
             for r in conn.execute("SELECT cluster_id, name FROM persons")}
    groups: dict = {}
    for f in faces:
        groups.setdefault(f["cluster_id"], []).append(f)

    n_c = len([k for k in groups if k is not None])
    h = [f"""<!doctype html><html><head><meta charset="utf-8">
<title>Face review</title><style>
body{{font-family:'Segoe UI',sans-serif;background:#111;color:#eee;margin:20px}}
h2{{border-bottom:1px solid #444;padding-bottom:6px}}
.grid{{display:flex;flex-wrap:wrap;gap:10px}}
.card{{width:130px;background:#1c1c1c;border-radius:6px;padding:6px}}
.card img{{width:118px;height:118px;object-fit:cover;border-radius:4px}}
.cap{{font-size:10px;color:#aaa;margin-top:4px;line-height:1.4}}
.meta{{color:#888;font-size:12px}}
</style></head><body>
<h1>人脸复核 · {n_c} 个人物 / {len(faces)} 张脸</h1>
<p class="meta">编辑 data/person_map.csv 填写名字后运行
<code>python src/cluster_faces.py --apply data/person_map.csv</code></p>"""]
    for cid in sorted(k for k in groups if k is not None):
        members = groups[cid]
        name = names.get(cid, "") or ""
        title = f"人物 #{cid} · {html.escape(name) or '（未命名）'} · {len(members)} 张"
        h.append(f"<h2>{title}</h2><div class='grid'>")
        h.extend(face_cells(members))
        h.append("</div>")
    if None in groups:
        h.append(f"<h2>未归簇 / 噪声 · {len(groups[None])} 张</h2><div class='grid'>")
        h.extend(face_cells(groups[None]))
        h.append("</div>")
    h.append("</body></html>")
    (cfg.DATA_DIR / "review.html").write_text("\n".join(h), encoding="utf-8")


def write_person_map(conn) -> None:
    out = cfg.DATA_DIR / "person_map.csv"
    rows = conn.execute(
        "SELECT cluster_id, name, face_count FROM persons ORDER BY cluster_id").fetchall()
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["cluster_id", "name"])
        for r in rows:
            w.writerow([r["cluster_id"], r["name"]])


def build_review(conn) -> None:
    """按当前 DB 状态重建全部复核产物（裁剪图 + review.html + person_map.csv）。"""
    write_review(conn)      # 内部已包含 save_crops
    write_person_map(conn)
    print(f"review page: {cfg.DATA_DIR / 'review.html'}")
    print(f"name sheet  : {cfg.DATA_DIR / 'person_map.csv'}")
    print(f"face crops  : {cfg.FACES_DIR}")


def apply_names(conn, path: Path) -> int:
    n = 0
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if not row or row[0].strip().lower() == "cluster_id":
                continue
            try:
                cid = int(row[0])
            except ValueError:
                continue
            name = row[1].strip() if len(row) > 1 else ""
            cur = conn.execute(
                "UPDATE persons SET name=?, updated_at=datetime('now') "
                "WHERE cluster_id=?", (name, cid))
            n += cur.rowcount
    conn.commit()
    print(f"applied names to {n} person(s)")
    for r in conn.execute("SELECT cluster_id, name, face_count FROM persons "
                          "ORDER BY cluster_id"):
        print(f"  #{r['cluster_id']} -> {r['name'] or '(未命名)'} "
              f"({r['face_count']} faces)")
    print("next: python src/cluster_faces.py --review   # 刷新复核页")
    return 0


def claim_faces(conn, name: str, ids_csv: str) -> int:
    """人工收编：把指定 face_id 归入同名人物（无则新建），并维护 persons 表。"""
    ids = [int(x) for x in ids_csv.split(",") if x.strip()]
    if not ids:
        print("no face ids given")
        return 1
    ph = ",".join("?" * len(ids))
    rows = conn.execute(
        f"SELECT id, cluster_id, embedding, det_score, face_size "
        f"FROM faces WHERE id IN ({ph})", ids).fetchall()
    if len(rows) != len(ids):
        print(f"warn: only {len(rows)}/{len(ids)} face ids found")

    prow = conn.execute(
        "SELECT cluster_id FROM persons WHERE name=?", (name,)).fetchone()
    if prow:
        cid = prow["cluster_id"]
    else:
        nxt = max(
            conn.execute("SELECT COALESCE(MAX(cluster_id),0) FROM faces").fetchone()[0],
            conn.execute("SELECT COALESCE(MAX(cluster_id),0) FROM persons").fetchone()[0])
        cid = nxt + 1

    touched = {r["cluster_id"] for r in rows
               if r["cluster_id"] is not None} - {cid}
    for r in rows:
        conn.execute("UPDATE faces SET cluster_id=? WHERE id=?", (cid, r["id"]))

    def refresh_person(c: int, nm: str | None) -> None:
        members = conn.execute(
            """SELECT id, embedding, det_score, face_size FROM faces
               WHERE cluster_id=?""", (c,)).fetchall()
        if not members:
            conn.execute("DELETE FROM persons WHERE cluster_id=?", (c,))
            return
        cent = np.vstack([np.frombuffer(m["embedding"], dtype=np.float32)
                          for m in members]).mean(axis=0)
        cent = cent / (np.linalg.norm(cent) + 1e-9)
        rep = max(members, key=lambda m: (m["det_score"], m["face_size"]))
        conn.execute(
            """INSERT INTO persons(cluster_id, name, rep_face_id, face_count,
                 centroid, updated_at)
               VALUES(?,?,?,?,?,datetime('now'))
               ON CONFLICT(cluster_id) DO UPDATE SET
                 name=COALESCE(excluded.name, persons.name),
                 rep_face_id=excluded.rep_face_id,
                 face_count=excluded.face_count,
                 centroid=excluded.centroid,
                 updated_at=datetime('now')""",
            (c, nm, rep["id"], len(members), cent.astype(np.float32).tobytes()))

    refresh_person(cid, name)
    for oc in touched:          # 被迁出的旧簇同步维护
        refresh_person(oc, None)
    conn.commit()
    total = conn.execute(
        "SELECT face_count FROM persons WHERE cluster_id=?", (cid,)).fetchone()[0]
    print(f"claimed {len(rows)} face(s) -> #{cid} {name} (total {total} faces)")
    print("next: python src/cluster_faces.py --review")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true", help="threshold sweep, read-only")
    ap.add_argument("--review", action="store_true",
                    help="rebuild review page + crops + person_map from current DB")
    ap.add_argument("--apply", type=str, default=None,
                    help="apply person_map.csv (cluster_id,name)")
    ap.add_argument("--sim", type=float, default=cfg.CLUSTER_SIM,
                    help=f"cluster sim threshold (default {cfg.CLUSTER_SIM})")
    ap.add_argument("--sims", type=str, default=None,
                    help="comma-separated sims for --scan, e.g. 0.5,0.55,0.6")
    ap.add_argument("--eval", type=str, default=None,
                    help="evaluate vs GT csv: gt_person,filename,det_score,face_size")
    ap.add_argument("--attach", type=float, default=cfg.ATTACH_SIM,
                    help=f"noise attach mean-sim threshold, <=0 disables "
                         f"(default {cfg.ATTACH_SIM})")
    ap.add_argument("--pair", type=float, default=cfg.SET_PAIR_SIM,
                    help=f"tight-set noise pair face-sim threshold, <=0 disables "
                         f"(default {cfg.SET_PAIR_SIM})")
    ap.add_argument("--claim", nargs=2, metavar=("NAME", "FACE_IDS"),
                    help="claim noise faces into a person: --claim 小明 12,13,40")
    args = ap.parse_args()

    conn = db.connect()
    db.init_db(conn)
    if args.apply:
        rc = apply_names(conn, Path(args.apply))
    elif args.claim:
        rc = claim_faces(conn, args.claim[0], args.claim[1])
    elif args.review:
        build_review(conn)
        rc = 0
    elif args.eval:
        sims = ([float(x) for x in args.sims.split(",")] if args.sims
                else list(cfg.SCAN_SIMS))
        rc = evaluate_gt(conn, Path(args.eval), sims, args.attach, args.pair)
    elif args.scan:
        sims = ([float(x) for x in args.sims.split(",")] if args.sims
                else list(cfg.SCAN_SIMS))
        _, embs = load_qualifying(conn)
        scan(embs, sims)
        rc = 0
    else:
        print(f"params: sim>={args.sim} | merge>={cfg.MERGE_SIM}, "
              f"min_samples={cfg.DBSCAN_MIN_SAMPLES}, "
              f"attach>={args.attach} (attach<=0 关闭)")
        rc = do_cluster(conn, args.sim, args.attach, args.pair)
    conn.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())


