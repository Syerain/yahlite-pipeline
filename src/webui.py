"""人物复核工作台 WebUI (纯标准库, 零新依赖)。

功能: 按机器分组展示 / 框选+Ctrl多选 / 右键菜单(随机命名/新建组/移动) /
      拖拽换组 / 人像-非人像机器分流 / 内容寻址可迁移 id (image_uid)。
Usage:
    python src/webui.py          # 浏览器打开 http://127.0.0.1:8765
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import csv

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import config as cfg
import db

import numpy as np
from sklearn.cluster import DBSCAN

THUMB_DIR = cfg.THUMBS_DIR
SOLO_GID = -2             # 特殊组别"独立组"的保留 id (photos.person_id)
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        ".webp": "image/webp", ".gif": "image/gif"}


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


def load_meta(conn) -> dict:
    """分组元信息 + 各池统计(不含照片明细, 响应保持 KB 级)。"""
    persons = []
    for r in conn.execute(
            "SELECT cluster_id, name, face_count, reviewed FROM persons "
            "ORDER BY cluster_id"):
        name = r["name"] or ""
        if not name:                    # 未分配组号 => 现场分配编码 (幂等)
            name = rand_group_name(conn)
            conn.execute("UPDATE persons SET name=? WHERE cluster_id=?",
                         (name, r["cluster_id"]))
        persons.append({"id": r["cluster_id"], "name": name,
                        "faces": r["face_count"],
                        "reviewed": bool(r["reviewed"])})
    conn.commit()
    inner = """
        SELECT p.id, p.image_uid, p.thumb_path, p.person_id, p.has_person,
               (SELECT COUNT(*) FROM faces f WHERE f.photo_id = p.id) AS n_faces,
               COALESCE(p.person_id,
                 (SELECT f.cluster_id FROM faces f
                   WHERE f.photo_id = p.id AND f.cluster_id IS NOT NULL
                   GROUP BY f.cluster_id
                   ORDER BY COUNT(*) DESC, MAX(f.det_score) DESC LIMIT 1)) AS gid
        FROM photos p
    """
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


def photos_page(conn, pool: str, page: int) -> dict:
    """按池分页返回照片明细 (每页 80 张, 响应 ~25KB)。"""
    size = 80
    inner = """
        SELECT p.id, p.image_uid, p.filename, p.thumb_path,
               p.person_id, p.has_person, p.person_score, p.width, p.height,
               (SELECT COUNT(*) FROM faces f WHERE f.photo_id = p.id) AS n_faces,
               COALESCE(p.person_id,
                 (SELECT f.cluster_id FROM faces f
                   WHERE f.photo_id = p.id AND f.cluster_id IS NOT NULL
                   GROUP BY f.cluster_id
                   ORDER BY COUNT(*) DESC, MAX(f.det_score) DESC LIMIT 1)) AS gid
        FROM photos p
    """
    if pool == "solo":
        where, args = "gid = -2", []
    elif pool == "noise":
        where = ("gid IS NULL AND (n_faces > 0 "
                 "OR COALESCE(has_person, 0) = 1)")
        args = []
    elif pool == "nonperson":
        where = ("gid IS NULL AND NOT (n_faces > 0 "
                 "OR COALESCE(has_person, 0) = 1)")
        args = []
    else:
        where = "gid = ?"
        args = [int(pool)]
    total = conn.execute(
        f"SELECT COUNT(*) FROM ({inner}) WHERE {where}", args).fetchone()[0]
    rows = conn.execute(
        f"SELECT * FROM ({inner}) WHERE {where} ORDER BY id LIMIT ? OFFSET ?",
        args + [size, page * size]).fetchall()
    photos = []
    for r in rows:
        photos.append({"uid": r["image_uid"] or "t" + str(r["id"]),
                       "file": r["filename"],
                       "thumb": Path(r["thumb_path"]).name
                       if r["thumb_path"] else "",
                       "faces": r["n_faces"], "score": r["person_score"],
                       "w": r["width"], "h": r["height"]})
    return {"photos": photos, "total": total, "page": page}


class Handler(BaseHTTPRequestHandler):
    server_version = "ReviewUI/1.0"
    protocol_version = "HTTP/1.1"   # keep-alive; 大 JSON 对浏览器 fetch 更友好

    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype="application/json", cache="no-store"):
        data = body if isinstance(body, bytes) else json.dumps(
            body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(data)
        try:
            with open(Path(cfg.LOGS_DIR) / "webui.log", "a",
                      encoding="utf-8") as f:
                f.write(f"{self.command} {self.path} -> {code}\n")
        except Exception:
            pass

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path == "/":
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/state":
            conn = db.connect()
            try:
                self._send(200, load_meta(conn))
            except Exception as e:
                self._send(500, {"error": str(e)})
            finally:
                conn.close()
        elif path == "/api/photos":
            qs = parse_qs(urlparse(self.path).query)
            pool = qs.get("pool", ["noise"])[0]
            page = int(qs.get("page", ["0"])[0])
            conn = db.connect()
            try:
                self._send(200, photos_page(conn, pool, page))
            except Exception as e:
                self._send(500, {"error": str(e)})
            finally:
                conn.close()
        elif path == "/api/rand_name":
            conn = db.connect()
            try:
                self._send(200, {"name": rand_group_name(conn)})
            finally:
                conn.close()
        elif path.startswith("/image/"):
            uid = path.rsplit("/", 1)[1]
            conn = db.connect()
            try:
                r = conn.execute("SELECT path FROM photos WHERE image_uid=?",
                                 (uid,)).fetchone()
                f = Path(r["path"]) if r and r["path"] else None
                if f and f.exists():
                    ext = f.suffix.lower()
                    self._send(200, f.read_bytes(),
                               MIME.get(ext, "application/octet-stream"),
                               cache="max-age=31536000, immutable")
                else:
                    self._send(404, {"error": "not found"})
            finally:
                conn.close()
        elif path.startswith("/thumbs/"):
            f = THUMB_DIR / Path(path).name
            if f.exists() and f.suffix.lower() in MIME:
                # 内容寻址文件名, 永不变更 => 浏览器可永久缓存
                self._send(200, f.read_bytes(), MIME[f.suffix.lower()],
                           cache="max-age=31536000, immutable")
            else:
                self._send(404, {"error": "not found"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            ln = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(ln) or b"{}")
        except Exception:
            self._send(400, {"error": "bad json"})
            return
        conn = db.connect()
        try:
            if path == "/api/move":
                uids = [str(u) for u in body.get("uids", [])]
                target = body.get("target")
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
                self._send(200, {"ok": True, "moved": len(uids)})
            elif path == "/api/split":
                gid = int(body["gid"])
                sim = float(body.get("sim", 0.75))
                self._send(200, split_group(conn, gid, sim))
            elif path == "/api/confirm":
                conn.execute("UPDATE persons SET reviewed=?, "
                             "updated_at=datetime('now') WHERE cluster_id=?",
                             (1 if body.get("reviewed") else 0,
                              int(body["id"])))
                conn.commit()
                self._send(200, {"ok": True})
            elif path == "/api/del_group":
                gid = int(body["id"])
                conn.execute("UPDATE faces SET cluster_id=NULL "
                             "WHERE cluster_id=?", (gid,))
                conn.execute("UPDATE photos SET person_id=NULL "
                             "WHERE person_id=?", (gid,))
                conn.execute("DELETE FROM persons WHERE cluster_id=?", (gid,))
                conn.commit()
                self._send(200, {"ok": True})
            elif path == "/api/recommend":
                self._send(200, recommend_groups(
                    conn, [str(u) for u in body.get("uids", [])]))
            elif path == "/api/rename":
                conn.execute("UPDATE persons SET name=? WHERE cluster_id=?",
                             (str(body.get("name", "")).strip(),
                              int(body["id"])))
                conn.commit()
                self._send(200, {"ok": True})
            elif path == "/api/new_group":
                name = (body.get("name") or rand_group_name(conn)).strip()
                nxt = max(
                    conn.execute("SELECT COALESCE(MAX(cluster_id),0) "
                                 "FROM persons").fetchone()[0],
                    conn.execute("SELECT COALESCE(MAX(cluster_id),0) "
                                 "FROM faces").fetchone()[0]) + 1
                conn.execute(
                    "INSERT INTO persons(cluster_id, name, face_count, updated_at) "
                    "VALUES(?,?,0,datetime('now'))", (nxt, name))
                conn.commit()
                self._send(200, {"ok": True, "id": nxt, "name": name})
            else:
                self._send(404, {"error": "not found"})
        except Exception as e:
            self._send(500, {"error": str(e)})
        finally:
            conn.close()


def recommend_groups(conn, uids) -> dict:
    """按组特征(成员照片场景向量均值)为所选照片推荐 top-3 目标组。

    组特征在每次调用时按当前内容重算 —— 即'内容状态更新时的抽象量化'。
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
    faces = conn.execute(
        "SELECT id, photo_id, embedding, det_score FROM faces "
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


PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>人物复核工作台</title>
<style>
body{font-family:'Segoe UI',sans-serif;background:#15171c;color:#e8e8e8;margin:0;padding:14px}
h1{font-size:18px;margin:0}
.bar{display:flex;gap:10px;align-items:center;margin-bottom:12px;flex-wrap:wrap}
.bar .sp{flex:1}
button{background:#2b3444;color:#dde;border:1px solid #3d4a5f;border-radius:6px;padding:6px 12px;cursor:pointer}
button:hover{background:#37455c}
.meta{color:#8a93a3;font-size:12px}
.group{margin:0 0 16px;border:1px solid #333;border-radius:8px;padding:10px}
.group.over{border-color:#4da3ff;background:#1a2430}
.ghead{font-weight:600;margin-bottom:8px;cursor:default}
.gname{color:#ffd27d}
.cnt{color:#888;font-weight:400}
.grid{display:flex;flex-wrap:wrap;gap:10px;min-height:44px}
.card{width:132px;background:#1f232b;border-radius:8px;padding:6px;cursor:grab;user-select:none}
.card img{width:120px;height:120px;object-fit:cover;border-radius:5px;display:block}
.card.sel{outline:3px solid #ffb020;background:#3a3222}
.cap{font-size:10px;color:#9aa;margin-top:4px;word-break:break-all;line-height:1.5}
.empty{color:#555;font-size:12px}
.pool{border-style:dashed;border-color:#3a3f49}
details{margin:0 0 16px}
summary{cursor:pointer;margin-bottom:8px;color:#aab}
.hidden{display:none}
#menu{position:fixed;background:#22262e;border:1px solid #444;border-radius:6px;padding:4px;z-index:99;min-width:220px;box-shadow:0 6px 20px rgba(0,0,0,.5)}
#menu div{padding:8px 12px;cursor:pointer;border-radius:4px;font-size:13px}
#menu div:hover{background:#3a4150}
#menu .sep{height:1px;background:#3a3f49;padding:0;margin:4px 0;cursor:default}
.selbox{position:absolute;border:1px solid #4da3ff;background:rgba(77,163,255,.15);z-index:50;pointer-events:none}
.more{margin:8px 0;display:inline-block}
.overlay{position:fixed;inset:0;background:rgba(0,0,0,.88);z-index:200;display:flex;flex-direction:column;align-items:center;justify-content:center}
.overlay img{max-width:92vw;max-height:80vh;border-radius:8px;box-shadow:0 10px 40px rgba(0,0,0,.6)}
.pvbar{margin-top:10px;color:#ccc;font-size:13px;word-break:break-all;max-width:90vw;text-align:center}
.pvbtns{margin-top:10px}
.flash{background:#233324 !important}
.group{display:flex;gap:10px;align-items:stretch}
.main{flex:1;min-width:0}
.info{width:200px;min-width:200px;background:#1b1f26;border-radius:8px;padding:8px;font-size:12px;display:flex;flex-direction:column;gap:6px}
.info .gname2{color:#ffd27d;font-weight:600;word-break:break-all}
.info .files{max-height:120px;overflow:auto;color:#9aa;font-size:10px;line-height:1.5;border-top:1px solid #2a2f38;padding-top:4px}
.info button{font-size:12px;padding:4px 8px;width:100%}
.rstate{color:#7fd07f;font-size:11px}
#floatwin{position:fixed;top:64px;right:16px;width:240px;background:#20242c;border:1px solid #4a5568;border-radius:8px;z-index:150;box-shadow:0 8px 24px rgba(0,0,0,.5)}
#fwhead{padding:8px 10px;cursor:move;background:#2b3444;border-radius:8px 8px 0 0;font-size:13px;user-select:none}
#fwlist{max-height:240px;overflow:auto}
#fwlist div{padding:6px 10px;font-size:12px;border-bottom:1px solid #333;display:flex;justify-content:space-between;gap:6px;align-items:center}
#fwlist button{padding:2px 6px;font-size:11px}
#fwlist .rname{word-break:break-all}
#fwpv{position:fixed;z-index:180;pointer-events:none;background:#000;border:1px solid #555;border-radius:6px;padding:4px;box-shadow:0 8px 24px rgba(0,0,0,.6)}
#fwpv img{width:240px;display:block;border-radius:4px}
</style></head>
<body>
<div class="bar">
  <h1>人物复核工作台</h1>
  <span id="stat" class="meta"></span>
  <span class="sp"></span>
  <button onclick="newGroup(false)">➕ 新建组(随机名)</button>
  <button onclick="refresh()">🔄 刷新</button>
</div>
<div id="groups"></div>
<div id="pools"></div>
<div id="floatwin" class="hidden">
  <div id="fwhead">✅ 已确认复核 (<span id="fwcnt">0</span>)<span id="fwmin" style="float:right;cursor:pointer">—</span></div>
  <div id="fwlist"></div>
</div>
<div id="fwpv" class="hidden"></div>
<div id="menu" class="hidden"></div>
<div class="meta">操作: 单击选中 / Ctrl+单击加选 / 空白处拖框多选 / 右键菜单(随机改名·新建组·移动) / 拖拽卡片到组头换组 / 拖到"未分组"移出</div>
<script>
let S = null;                       // {groups, stats} — 仅元信息
let SEL = new Set();
const SECT = {};                    // gid -> {photos, total, page, done, loading}
const PAGE_SIZE = 80;
const board = document.getElementById('groups');
const poolsEl = document.getElementById('pools');
const menu = document.getElementById('menu');

async function api(path, body) {
  const r = await fetch(path, {method: 'POST', cache: 'no-store',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body || {})});
  const j = await r.json();
  if (!r.ok || j.error) throw new Error(j.error || ('HTTP ' + r.status));
  return j;
}
async function refresh() {
  try {
    const r = await fetch('/api/state', {cache: 'no-store'});
    if (!r.ok) throw new Error('http ' + r.status);
    S = await r.json();
    for (const k in SECT) delete SECT[k];
    SEL.clear();
    render();
    S.groups.forEach(g => loadMore(String(g.id)));
    loadMore('solo');
    loadMore('noise');
  } catch (e) {
    const st = document.getElementById('stat');
    if (st) st.textContent = '⚠ 服务未响应, 2 秒后自动重试… (确认 python src/webui.py 在运行)';
    setTimeout(refresh, 2000);
  }
}
function el(tag, cls, html) {
  const d = document.createElement(tag);
  if (cls) d.className = cls;
  if (html != null) d.innerHTML = html;
  return d;
}
function sectState(gid) {
  if (!SECT[gid]) SECT[gid] = {photos: [], total: 0, page: 0,
                               done: false, loading: false};
  return SECT[gid];
}
function sectEl(gid) {
  return document.querySelector('section[data-gid="' + gid + '"]');
}
function card(p, gid) {
  const d = el('div', 'card' + (SEL.has(p.uid) ? ' sel' : ''));
  d.draggable = true;
  d.dataset.uid = p.uid;
  d.dataset.gid = gid;
  const badge = p.faces > 1 ? ' [' + p.faces + '脸]' : '';
  const sc = (p.score != null && p.score > 0) ? ' 分' + Number(p.score).toFixed(2) : '';
  d.innerHTML = '<img loading="lazy" src="thumbs/' + p.thumb + '">' +
    '<div class="cap">#' + p.uid.slice(1, 9) + badge + sc + '<br>' +
    p.file.replace(/</g, '&lt;') + '</div>';
  d.addEventListener('click', () => toggleSel(p.uid));
  d.addEventListener('dragstart', e => {
    if (!SEL.has(p.uid)) { SEL.clear(); SEL.add(p.uid); renderSel(); }
    e.dataTransfer.setData('text/plain', [...SEL].join(','));
  });
  d.addEventListener('contextmenu', e => {
    e.preventDefault();
    if (!SEL.has(p.uid)) { SEL.clear(); SEL.add(p.uid); renderSel(); }
    showMenu(e.clientX, e.clientY);
  });
  return d;
}
function toggleSel(uid) {
  if (SEL.has(uid)) SEL.delete(uid); else SEL.add(uid);
  renderSel();
}
function renderSel() {
  document.querySelectorAll('.card').forEach(
    c => c.classList.toggle('sel', SEL.has(c.dataset.uid)));
  updateBar();
}
function section(gid, title, cls) {
  const sec = el('section', 'group ' + (cls || ''));
  sec.dataset.gid = gid;
  sec.appendChild(el('div', 'ghead',
    '<span class="gname">' + title + '</span> <span class="cnt"></span>'));
  const grid = el('div', 'grid');
  sec.appendChild(grid);
  const moreBtn = el('button', 'more', '');
  moreBtn.style.display = 'none';
  moreBtn.addEventListener('click', () => loadMore(gid));
  sec.appendChild(moreBtn);
  sec.addEventListener('dragover', e => {
    e.preventDefault(); sec.classList.add('over');
  });
  sec.addEventListener('dragleave', () => sec.classList.remove('over'));
  sec.addEventListener('drop', e => {
    e.preventDefault(); sec.classList.remove('over');
    move(e.dataTransfer.getData('text/plain'), gid);
  });
  return sec;
}
async function loadMore(gid) {
  const st = sectState(gid);
  if (st.done || st.loading) return;
  st.loading = true;
  const sec = sectEl(gid);
  try {
    const r = await fetch('/api/photos?pool=' + encodeURIComponent(gid) +
      '&page=' + st.page, {cache: 'no-store'});
    if (!r.ok) throw new Error('http ' + r.status);
    const d = await r.json();
    const grid = sec.querySelector('.grid');
    d.photos.forEach(p => grid.appendChild(card(p, String(gid))));
    st.photos = st.photos.concat(d.photos);
    st.page += 1;
    st.total = d.total;
    st.done = st.photos.length >= d.total;
    if (d.total === 0) grid.appendChild(el('div', 'empty', '（空）'));
  } catch (e) {
    st.done = false;
    const grid = sec && sec.querySelector('.grid');
    if (grid) grid.appendChild(el('div', 'empty', '⚠ 加载失败, 点"显示更多"重试'));
  } finally {
    st.loading = false;
    updateMore(gid);
    const cnt = sec && sec.querySelector('.cnt');
    if (cnt) cnt.textContent = '(' + st.total + ' 张)';
    const files = sec && sec.querySelector('.files');
    if (files && st.photos.length) {
      files.innerHTML = st.photos.slice(0, 40)
        .map(p => hsc(p.file)).join('<br>') +
        (st.photos.length > 40 ? '<br>…' : '');
    }
    updateBar();
  }
}
function updateMore(gid) {
  const sec = sectEl(gid);
  if (!sec) return;
  const st = sectState(gid);
  const moreBtn = sec.querySelector('.more');
  if (!moreBtn) return;
  const rest = st.total - st.photos.length;
  moreBtn.style.display = (!st.done && rest > 0) ? '' : 'none';
  moreBtn.textContent = (st.loading ? '加载中…' : '显示更多') +
    ' (剩余 ' + rest + ')';
}
function hsc(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;');
}
function groupSection(g) {
  const sec = el('section', 'group');
  sec.dataset.gid = String(g.id);
  const info = el('div', 'info');
  info.innerHTML = '<div class="gname2">' + hsc(g.name || '#' + g.id) + '</div>' +
    '<div>组号 #' + g.id + '</div>' +
    '<div>机器脸 ' + g.faces + ' 张</div>' +
    '<div class="files"></div>' +
    '<div class="rstate">' + (g.reviewed ? '已复核 ✅' : '未复核') + '</div>';
  const b1 = el('button', '', '✅ 确认复核');
  b1.addEventListener('click', () => {
    api('/api/confirm', {id: g.id, reviewed: 1})
      .then(() => refresh())
      .catch(e => alert('确认复核失败: ' + e.message));
  });
  const b2 = el('button', '', '🗑 删除组');
  b2.addEventListener('click', () => {
    if (!confirm('删除组 #' + g.id + ' (' + (g.name || '未命名') +
        ')?\\n成员将全部归入噪声, 可重新拖入。')) return;
    api('/api/del_group', {id: g.id})
      .then(() => refresh())
      .catch(e => alert('删除组失败: ' + e.message));
  });
  info.append(b1, b2);
  sec.appendChild(info);
  const main = el('div', 'main');
  main.appendChild(el('div', 'ghead', '<span class="cnt"></span>'));
  const grid = el('div', 'grid');
  main.appendChild(grid);
  const moreBtn = el('button', 'more', '');
  moreBtn.style.display = 'none';
  moreBtn.addEventListener('click', () => loadMore(String(g.id)));
  main.appendChild(moreBtn);
  sec.appendChild(main);
  sec.addEventListener('dragover', e => {
    e.preventDefault(); sec.classList.add('over');
  });
  sec.addEventListener('dragleave', () => sec.classList.remove('over'));
  sec.addEventListener('drop', e => {
    e.preventDefault(); sec.classList.remove('over');
    move(e.dataTransfer.getData('text/plain'), String(g.id));
  });
  return sec;
}
function render() {
  board.innerHTML = '';
  const conf = [];
  S.groups.forEach(g => {
    if (g.reviewed) conf.push(g);
    else board.appendChild(groupSection(g));
  });
  poolsEl.innerHTML = '';
  poolsEl.appendChild(section('solo', '独立组', 'pool'));
  poolsEl.appendChild(section('noise', '未分组 / 噪声', 'pool'));
  const det = el('details', 'pool');
  det.appendChild(el('summary', '',
    '非人像 — 已登记数据库, 不参与人物复核'));
  const np = el('div', 'grid');
  det.appendChild(np);
  det.addEventListener('toggle', () => {
    if (det.open) loadMore('nonperson');
  });
  poolsEl.appendChild(det);
  renderFloatwin(conf);
  updateBar();
}
function renderFloatwin(conf) {
  let fw = document.getElementById('floatwin');
  if (!conf.length) { fw.classList.add('hidden'); return; }
  fw.classList.remove('hidden');
  document.getElementById('fwcnt').textContent = conf.length;
  const list = document.getElementById('fwlist');
  list.innerHTML = '';
  conf.forEach(g => {
    const d = el('div', '', '');
    const sp = el('span', 'rname',
      hsc(g.name || '#' + g.id) + ' (' + g.faces + '脸)');
    const b = el('button', '', '↩');
    b.title = '撤销复核(回到主列表)';
    b.addEventListener('click', async () => {
      await api('/api/confirm', {id: g.id, reviewed: 0});
      refresh();
    });
    d.append(sp, b);
    d.addEventListener('mouseenter', () => {
      if (!g.preview) return;
      const pv = document.getElementById('fwpv');
      pv.innerHTML = '';
      const im = document.createElement('img');
      im.src = 'thumbs/' + g.preview;
      pv.appendChild(im);
      pv.classList.remove('hidden');
      const r = d.getBoundingClientRect();
      pv.style.top = Math.max(8, r.top - 60) + 'px';
      pv.style.left = Math.max(8, r.left - 258) + 'px';
    });
    d.addEventListener('mouseleave', () => {
      document.getElementById('fwpv').classList.add('hidden');
    });
    list.appendChild(d);
  });
}
function makeDraggable(head, win) {
  head.addEventListener('mousedown', e => {
    if (e.target.id === 'fwmin') return;
    const r = win.getBoundingClientRect();
    const offX = e.clientX - r.left, offY = e.clientY - r.top;
    win.style.right = 'auto';
    const mv = ev => {
      win.style.left = Math.max(0, ev.clientX - offX) + 'px';
      win.style.top = Math.max(0, ev.clientY - offY) + 'px';
    };
    const up = () => {
      document.removeEventListener('mousemove', mv);
      document.removeEventListener('mouseup', up);
    };
    document.addEventListener('mousemove', mv);
    document.addEventListener('mouseup', up);
    e.preventDefault();
  });
}
function updateBar() {
  document.getElementById('stat').textContent =
    '已选 ' + SEL.size + ' 张 | 照片 ' + S.stats.photos + ' | 已分组 ' +
    S.stats.grouped + ' | 噪声 ' + S.stats.noise + ' | 独立组 ' +
    S.stats.solo + ' | 非人像 ' + S.stats.nonperson;
}
async function move(uidsCsv, gid) {
  const uids = uidsCsv.split(',').filter(x => x);
  if (!uids.length) return;
  const target = gid === 'solo' ? 'solo'
    : gid === 'noise' ? 'noise' : parseInt(gid, 10);
  await api('/api/move', {uids, target});
  SEL.clear();
  await refresh();
}
async function newGroup(moveAfter) {
  const r = await api('/api/new_group', {});
  if (moveAfter && SEL.size) await move([...SEL].join(','), r.id);
  else refresh();
}
async function renameGroup(gid, name) {
  await api('/api/rename', {id: Number(gid), name});
  refresh();
}

async function showMenu(x, y) {
  menu.innerHTML = '';
  const gids = new Set();
  SEL.forEach(uid => {
    const c = document.querySelector('.card[data-uid="' + uid + '"]');
    if (c) {
      const g = c.dataset.gid;
      if (g !== 'null' && g != null) gids.add(g);
    }
  });
  const add = (label, fn) => {
    const d = el('div', '', label);
    d.addEventListener('click', () => {
      hideMenu();
      Promise.resolve(fn()).catch(e =>
        alert('操作失败: ' + (e && e.message ? e.message : e)));
    });
    menu.appendChild(d);
  };
  const sep = () => menu.appendChild(el('div', 'sep', ''));
  add('🎲 本组随机改名', async () => {
    if (gids.size !== 1) { alert('请只选择同一组内的图片后再随机改名'); return; }
    const r = await (await fetch('/api/rand_name')).json();
    await renameGroup([...gids][0], r.name);
  });
  if (SEL.size) {
    add('🔍 预览大图', () => showPreview());
    add('🔢 指定编号移入…', () => {
      const code = prompt('输入目标组别编号 (如 EE-38560 或完整编号):');
      if (!code) return;
      const g = findGroupByCode(code);
      if (!g) { alert('未找到该编号的组: ' + code); return; }
      move([...SEL].join(','), g.id);
    });
    add('➕ 新建组(随机码)并移入', async () => {
      const r = await api('/api/new_group', {});
      await move([...SEL].join(','), r.id);
      const sec = sectEl(String(r.id));
      if (sec) {
        sec.scrollIntoView({behavior: 'smooth', block: 'center'});
        sec.classList.add('flash');
        setTimeout(() => sec.classList.remove('flash'), 1600);
      }
    });
    add('📦 移入独立组', () => move([...SEL].join(','), 'solo'));
    add('↩ 移出组(未分组)', () => move([...SEL].join(','), 'noise'));
    if (gids.size === 1)
      add('✂ 拆分此组(严格重聚类 0.75)', async () => {
        const gid = Number([...gids][0]);
        if (!confirm('对组 #' + gid + ' 按相似度 0.75 严格重聚类并拆分子组?\\n' +
            '拆分噪声脸将留在原组(组名保留)。')) return;
        const r = await api('/api/split', {gid, sim: 0.75});
        if (!r.ok) { alert('拆分失败: ' + (r.error || '')); return; }
        alert('拆分完成: 新建 ' + (r.new_groups || []).length +
              ' 组, 原组剩余 ' + r.residual + ' 张脸');
        SEL.clear();
        await refresh();
      });
  }
  const recBox = el('div', '',
    '<div class="meta" style="padding:8px 12px">🎯 推荐移入计算中…</div>');
  sep();
  menu.appendChild(recBox);
  sep();
  add('🔄 刷新', refresh);
  add('✖ 取消选择', () => { SEL.clear(); renderSel(); });
  menu.classList.remove('hidden');
  menu.style.left = Math.min(x, window.innerWidth - 260) + 'px';
  menu.style.top = Math.min(y, window.innerHeight - 400) + 'px';
  if (SEL.size) {
    const r = await api('/api/recommend', {uids: [...SEL]});
    const recWrap = el('div', '', '');
    (r.recs || []).forEach(rec => {
      const d = el('div', '', '🎯 移到: ' + (rec.name || ('#' + rec.id)) +
        ' <span class="meta">(' + rec.sim + ')</span>');
      d.addEventListener('click', () => {
        hideMenu();
        move([...SEL].join(','), rec.id);
      });
      recWrap.appendChild(d);
    });
    if (!(r.recs || []).length)
      recWrap.appendChild(el('div', 'meta', '（暂无足够特征的推荐）'));
    menu.insertBefore(recWrap, recBox);
    recBox.remove();
  }
}
function findGroupByCode(code) {
  const norm = code.trim().toUpperCase().replace(/^G-/, '');
  const cands = S.groups.filter(g => {
    const n = (g.name || '').toUpperCase().replace(/^G-/, '');
    return n === norm || n.endsWith('-' + norm);
  });
  return cands[0] || null;
}
function showPreview() {
  const uids = [...SEL];
  if (!uids.length) return;
  let idx = 0;
  const ov = el('div', 'overlay');
  const img = document.createElement('img');
  const bar = el('div', 'pvbar', '');
  const btns = el('div', 'pvbtns');
  const prev = el('button', '', '◀ 上一张');
  const next = el('button', '', '下一张 ▶');
  const close = el('button', '', '关闭 (Esc)');
  const setIdx = () => {
    const uid = uids[idx];
    img.src = '/image/' + uid;
    const c = document.querySelector('.card[data-uid="' + uid + '"] .cap');
    bar.textContent = c ? c.textContent : uid;
    prev.style.visibility = idx > 0 ? 'visible' : 'hidden';
    next.style.visibility = idx < uids.length - 1 ? 'visible' : 'hidden';
  };
  prev.addEventListener('click', ev => {
    ev.stopPropagation();
    idx = Math.max(0, idx - 1); setIdx();
  });
  next.addEventListener('click', ev => {
    ev.stopPropagation();
    idx = Math.min(uids.length - 1, idx + 1); setIdx();
  });
  close.addEventListener('click', ev => { ev.stopPropagation(); ov.remove(); });
  btns.append(prev, next, close);
  ov.append(img, bar, btns);
  ov.addEventListener('click', () => ov.remove());
  document.body.appendChild(ov);
  setIdx();
  const esc = ev => {
    if (ev.key === 'Escape') {
      ov.remove();
      document.removeEventListener('keydown', esc);
    }
  };
  document.addEventListener('keydown', esc);
}
function hideMenu() { menu.classList.add('hidden'); }
document.addEventListener('click', e => {
  if (!e.target.closest('#menu')) hideMenu();
});

let box = null, boxX = 0, boxY = 0, boxKeep = false;
document.addEventListener('mousedown', e => {
  if (e.button !== 0) return;
  if (e.target.closest('.card') || e.target.closest('#menu') ||
      e.target.closest('button') || e.target.closest('details') ||
      e.target.tagName === 'SUMMARY') return;
  if (!e.target.closest('.grid') && !e.target.closest('.ghead') &&
      !e.target.closest('.group') && e.target.id !== 'groups' &&
      e.target.id !== 'pools') return;
  boxKeep = e.ctrlKey || e.metaKey;
  if (!boxKeep) SEL.clear();
  box = el('div', 'selbox');
  document.body.appendChild(box);
  boxX = e.pageX; boxY = e.pageY; drawBox(e);
  const mv = ev => drawBox(ev);
  const up = ev => {
    document.removeEventListener('mousemove', mv);
    document.removeEventListener('mouseup', up);
    const r = {x1: Math.min(boxX, ev.pageX), y1: Math.min(boxY, ev.pageY),
               x2: Math.max(boxX, ev.pageX), y2: Math.max(boxY, ev.pageY)};
    box.remove(); box = null;
    document.querySelectorAll('.card').forEach(c => {
      const b = c.getBoundingClientRect();
      const x1 = window.scrollX + b.left, y1 = window.scrollY + b.top;
      const x2 = x1 + b.width, y2 = y1 + b.height;
      if (x1 < r.x2 && x2 > r.x1 && y1 < r.y2 && y2 > r.y1)
        SEL.add(c.dataset.uid);
    });
    renderSel();
  };
  document.addEventListener('mousemove', mv);
  document.addEventListener('mouseup', up);
  e.preventDefault();
});
function drawBox(e) {
  box.style.left = Math.min(boxX, e.pageX) + 'px';
  box.style.top = Math.min(boxY, e.pageY) + 'px';
  box.style.width = Math.abs(e.pageX - boxX) + 'px';
  box.style.height = Math.abs(e.pageY - boxY) + 'px';
}

makeDraggable(document.getElementById('fwhead'),
              document.getElementById('floatwin'));
document.getElementById('fwmin').addEventListener('click', () => {
  document.getElementById('fwlist').classList.toggle('hidden');
});
refresh();

</script></body></html>"""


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", metavar="CSV",
                    help="导出人工分组快照 (复核完成后执行)")
    ap.add_argument("--import-assignments", metavar="CSV",
                    help="按 image_uid 恢复人工分组 (重聚后/迁移后执行)")
    ap.add_argument("--checkpoint", action="store_true",
                    help="将 WAL 落盘合并进 photos.db (备份前执行)")
    args = ap.parse_args()

    conn = db.connect()
    db.init_db(conn)
    migrate_legacy_group_names(conn)
    if args.export:
        rc = export_assignments(conn, Path(args.export))
    elif args.import_assignments:
        rc = import_assignments(conn, Path(args.import_assignments))
    elif args.checkpoint:
        checkpoint(conn)
        print("WAL checkpoint done")
        rc = 0
    else:
        conn.close()
        addr = ("127.0.0.1", cfg.WEBUI_PORT)
        httpd = ThreadingHTTPServer(addr, Handler)
        print(f"人物复核工作台: http://127.0.0.1:{cfg.WEBUI_PORT}  (Ctrl+C 停止)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("bye")
        return 0
    conn.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())


