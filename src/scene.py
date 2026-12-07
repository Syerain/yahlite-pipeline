"""Scene utilities: tight-set (套图) detection + scene-based noise attach."""
from __future__ import annotations

import sqlite3
from collections import defaultdict

import numpy as np

import config as cfg

# 紧套图结果的模块内惰性缓存: 键相同则直接复用上一次的返回值。
# 键由四元组构成, 依次为数据库文件标识, scene_emb 非空行数, 这些行的最大 id,
# 当前阈值。前三者来自一条标量查询, 用于感知行集合的变化; 阈值入键使
# cfg.SET_SIM_TIGHT 在运行期被改写时不会命中旧结果。
_CACHE_KEY: tuple | None = None
_CACHE_VAL: tuple | None = None

# 分块矩阵乘的块边长。峰值内存为块内 _BLOCK 乘 _BLOCK 个 float32 布尔/数值,
# 与照片总数无关, 因此不必一次性分配 n 乘 n 的完整相似度矩阵。
_BLOCK = 512


def clear_cache() -> None:
    """清空紧套图缓存。

    写入 photos.scene_emb 的调用方应在数据变更后主动调用一次; 这样即使变更
    未改变 (行数, 最大 id) 这两个标量, 也不会读到变更前的结果。
    """
    global _CACHE_KEY, _CACHE_VAL
    _CACHE_KEY = None
    _CACHE_VAL = None


def _db_tag(conn) -> str:
    """返回数据库文件标识, 使缓存不跨库混用。

    PRAGMA database_list 的第三列是主库文件的绝对路径。内存库该列为空串,
    此时退化为连接对象标识, 保证不同连接之间不共享同一条缓存。
    """
    try:
        for row in conn.execute("PRAGMA database_list"):
            if str(row[1]) == "main":
                path = str(row[2] or "")
                return path if path else f"mem:{id(conn)}"
    except sqlite3.Error:                # 非 sqlite3 连接对象: 退化为对象标识
        pass
    return f"unknown:{id(conn)}"


def _cache_key(conn) -> tuple:
    """用一条极廉价的标量查询构造缓存键。"""
    row = conn.execute(
        "SELECT COUNT(*), MAX(id) FROM photos WHERE scene_emb IS NOT NULL").fetchone()
    n_vec, max_id = int(row[0]), int(row[1] or 0)
    return (_db_tag(conn), n_vec, max_id, float(cfg.SET_SIM_TIGHT))


def build_tight_sets(conn) -> tuple:
    """照片级紧套图: 场景向量余弦 >= SET_SIM_TIGHT 的连通分量。

    返回 (photo_id -> 套图序号 映射, 套图个数)。无向量的照片不在映射内。
    结果按缓存键保存在模块内, 键不变时直接返回上一次的结果; 返回的映射是
    缓存本体, 调用方只读, 不得就地修改。
    """
    global _CACHE_KEY, _CACHE_VAL
    key = _cache_key(conn)
    if _CACHE_KEY == key and _CACHE_VAL is not None:
        return _CACHE_VAL
    rows = conn.execute(
        "SELECT id, scene_emb FROM photos WHERE scene_emb IS NOT NULL").fetchall()
    ids = [r["id"] for r in rows]
    if not ids:
        _CACHE_KEY, _CACHE_VAL = key, ({}, 0)
        return _CACHE_VAL
    embs = np.vstack([np.frombuffer(r["scene_emb"], dtype=np.float16)
                      .astype(np.float32) for r in rows])
    n = len(ids)
    thr = float(cfg.SET_SIM_TIGHT)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # 只遍历相似度矩阵的上三角, 即列索引严格大于行索引的那些对。
    # 行块 [i0, i1) 与列块 [j0, j1) 且 j0 >= i0: 非对角块 (j0 > i0) 的列全局索引
    # 全部大于行全局索引, 天然落在上三角; 对角块再用 k=1 取严格上三角。
    # 于是每一对相似度只计算一次, 且任意时刻只驻留一个块。
    for i0 in range(0, n, _BLOCK):
        i1 = min(n, i0 + _BLOCK)
        for j0 in range(i0, n, _BLOCK):
            j1 = min(n, j0 + _BLOCK)
            sim = embs[i0:i1] @ embs[j0:j1].T
            hit = sim >= thr
            if i0 == j0:
                hit = np.triu(hit, k=1)
            for ri, cj in np.argwhere(hit):
                a, b = find(i0 + int(ri)), find(j0 + int(cj))
                if a != b:
                    parent[a] = b
    seq: dict = {}
    out: dict = {}
    for i, pid in enumerate(ids):
        r = find(i)
        seq.setdefault(r, len(seq) + 1)
        out[pid] = seq[r]
    _CACHE_KEY, _CACHE_VAL = key, (out, len(seq))
    return _CACHE_VAL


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

    # 套图序号 -> 该套图内全部脸的簇号集合。在候选收集循环之前一次建好,
    # 循环内只做字典查表; 原写法在每张候选照片上重扫 by_photo, 为 O(n^2)。
    set_labs: dict = defaultdict(set)
    for pid, idxs in by_photo.items():
        sid = setid.get(pid)
        if sid is None:
            continue
        set_labs[sid].update(int(labels[j]) for j in idxs)
    for labs in set_labs.values():
        labs.discard(-1)                 # 噪声不构成簇证据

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
        if not set_labs.get(sid):        # 该套图无已有簇 => scene_pair 的辖区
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

    安全阀: 该脸与簇内成员的最大人脸相似度须 >= FACE_FLOOR, 否则同背景不同人
    (双人照/同屋不同模特)仅靠场景证据会误吸, 人脸下限兜底。
    多脸照片只有在"全部脸同簇"时才算证据, 故同图双人(如 p7/p8)不会误吸。
    参照成员固定为进入本函数时的标签, 本轮新吸附的脸不参与后续候选的判定,
    因此结果与照片的遍历顺序无关。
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
        # 必须剔除 -1: 单脸噪声照片的 labs 为 {-1}, 长度为 1, 故 photo_lab 取 -1
        # 而非 None, 于是候选脸自身所在的套图必然把 -1 计入证据。若保留 -1, 则当
        # 套图内恰有一个真实簇时 ev 为 {簇号, -1}, 被下方的 len(ev) != 1 拦下,
        # 设计意图中的吸附永远不可达; 而纯噪声套图的 ev 为 {-1}, 会被当作证据把
        # 标签 -1 写回 -1, 属空转。剔除后分工与 scene_pair 的约定一致: 有唯一真实
        # 簇的套图归本函数, 无簇证据的套图归 scene_pair。
        if sid is not None and lab is not None and lab != -1:
            set_ev[sid].add(lab)
    # 簇号 -> 成员索引。在循环外一次建好, 循环内直接取用;
    # 原写法对每张待吸附的噪声脸都重扫一遍 labels, 为 O(噪声数 乘 总脸数)。
    # 索引 -1 (噪声) 一并收录: 当该套图唯一的证据仍是 -1 时, 原实现以全体噪声脸
    # 为参照, 而候选脸自身在其中, 其自相似度使判定必然通过, 标签保持 -1 不变、
    # 返回值加一。收录 -1 才能与这一历史计数语义逐位对齐。
    members: dict = defaultdict(list)
    for j, lab in enumerate(labels):
        members[int(lab)].append(j)
    # 簇号 -> 成员嵌入矩阵, 按需构造且每个簇只构造一次。
    # 有了该矩阵, 求某脸到簇内成员的最大相似度就是一次矩阵向量乘。
    members_mat: dict = {}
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
        mat = members_mat.get(target)
        if mat is None:
            idxs_t = members.get(target)
            if not idxs_t:          # 兜底: 目标簇无可用成员时跳过
                continue
            mat = np.vstack([np.frombuffer(rows[j]["embedding"], dtype=np.float32)
                             for j in idxs_t])
            members_mat[target] = mat
        e = np.frombuffer(rows[i]["embedding"], dtype=np.float32)
        best = float((mat @ e).max())
        if best < cfg.FACE_FLOOR:
            continue
        labels[i] = target
        n += 1
    return n
