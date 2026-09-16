"""Scene utilities: tight-set (套图) detection + scene-based noise attach."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

import config as cfg


def build_tight_sets(conn) -> tuple:
    """照片级紧套图: 场景向量余弦 >= SET_SIM_TIGHT 的连通分量。

    返回 (photo_id -> 套图序号 映射, 套图个数)。无向量的照片不在映射内。
    """
    rows = conn.execute(
        "SELECT id, scene_emb FROM photos WHERE scene_emb IS NOT NULL").fetchall()
    ids = [r["id"] for r in rows]
    if not ids:
        return {}, 0
    embs = np.vstack([np.frombuffer(r["scene_emb"], dtype=np.float16)
                      .astype(np.float32) for r in rows])
    parent = list(range(len(ids)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i0 in range(0, len(ids), 512):
        sim = embs[i0:i0 + 512] @ embs.T
        for ri, row in enumerate(sim):
            for j in np.where(row >= cfg.SET_SIM_TIGHT)[0]:
                a, b = find(i0 + ri), find(int(j))
                if a != b:
                    parent[a] = b
    seq: dict = {}
    out: dict = {}
    for i, pid in enumerate(ids):
        r = find(i)
        seq.setdefault(r, len(seq) + 1)
        out[pid] = seq[r]
    return out, len(seq)


def scene_pair(conn, labels: np.ndarray, rows, pair_sim: float) -> int:
    """同紧套图内噪声-噪声配对: 无核心簇的两脸/多脸人物靠场景证据成新簇。

    条件: 同紧套图 + 单脸照片 + 该套图无任何已有簇证据(那种归 scene_attach 管)
          + 组内人脸两两相似度 >= pair_sim + 性别不冲突。
    返回新建人物簇数。
    """
    if not pair_sim or pair_sim <= 0:
        return 0
    setid, _ = build_tight_sets(conn)
    by_photo: dict = defaultdict(list)
    for i, r in enumerate(rows):
        by_photo[r["photo_id"]].append(i)
    embs = {i: np.frombuffer(rows[i]["embedding"], dtype=np.float32)
            for i in range(len(rows))}

    def gok(idxs) -> bool:
        gs = {rows[i]["gender"] for i in idxs if rows[i]["gender"]}
        return len(gs) <= 1

    cand: dict = defaultdict(list)
    for pid, idxs in by_photo.items():
        if len(idxs) != 1:
            continue
        i = idxs[0]
        if int(labels[i]) != -1:
            continue
        sid = setid.get(pid)
        if sid is None:
            continue
        set_lab = {int(labels[j]) for p2, idxs2 in by_photo.items()
                   if setid.get(p2) == sid for j in idxs2}
        set_lab.discard(-1)
        if not set_lab:                      # 该套图无已有簇 => scene_pair 的辖区
            cand[sid].append(i)

    new = 0
    for sid, idxs in cand.items():
        if len(idxs) < 2:
            continue
        groups: list = []
        for i in idxs:
            placed = False
            for g in groups:
                if all(float(embs[i] @ embs[j]) >= pair_sim for j in g) \
                        and gok(g + [i]):
                    g.append(i)
                    placed = True
                    break
            if not placed:
                groups.append([i])
        for g in groups:
            if len(g) < 2:
                continue
            new += 1
            cid = int(labels.max()) + 1
            for i in g:
                labels[i] = cid
    return new


def scene_attach(conn, labels: np.ndarray, rows) -> int:
    """紧套图 must-link: 单脸照片的噪声脸, 其套图若已有唯一簇证据 => 归入。

    安全阀: 该脸与簇内成员的最大人脸相似度须 >= FACE_FLOOR —— 同背景不同人
    (双人照/同屋不同模特)仅靠场景证据会误吸, 人脸下限兜底。
    多脸照片只有在"全部脸同簇"时才算证据 —— 同图双人(如 p7/p8)不会误吸。
    返回吸附张数。
    """
    setid, _ = build_tight_sets(conn)
    by_photo: dict = defaultdict(list)
    for i, r in enumerate(rows):
        by_photo[r["photo_id"]].append(i)
    photo_lab: dict = {}
    for pid, idxs in by_photo.items():
        labs = {int(labels[i]) for i in idxs}
        photo_lab[pid] = next(iter(labs)) if len(labs) == 1 else None
    set_ev: dict = defaultdict(set)
    for pid, lab in photo_lab.items():
        sid = setid.get(pid)
        if sid is not None and lab is not None:
            set_ev[sid].add(lab)
    n = 0
    for pid, idxs in by_photo.items():
        if len(idxs) != 1:          # 只吸附单脸照片(双人照留给人工 --claim)
            continue
        i = idxs[0]
        if int(labels[i]) != -1:
            continue
        sid = setid.get(pid)
        ev = set_ev.get(sid) if sid is not None else None
        if not ev or len(ev) != 1:
            continue
        target = next(iter(ev))
        e = np.frombuffer(rows[i]["embedding"], dtype=np.float32)
        midx = [j for j, lab in enumerate(labels) if int(lab) == target]
        best = max(float(e @ np.frombuffer(rows[j]["embedding"], dtype=np.float32))
                   for j in midx)
        if best < cfg.FACE_FLOOR:
            continue
        labels[i] = target
        n += 1
    return n
