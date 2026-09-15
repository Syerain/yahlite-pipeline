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
    if row:  # 文件内容变了 -> 删掉重来（faces 级联删除）
        conn.execute("DELETE FROM photos WHERE id=?", (row["id"],))

    img = decode_pil(path)
    w, h = img.size
    phash = str(imagehash.phash(img))
    exif = read_exif(img)

    thumb = img.copy()
    thumb.thumbnail((THUMB_MAX_SIDE, THUMB_MAX_SIDE))
    thumb_path = cfg.THUMBS_DIR / f"{fhash[:32]}.jpg"
    thumb.save(str(thumb_path), "JPEG", quality=THUMB_JPEG_Q)

    conn.execute(
        """INSERT INTO photos(path, filename, ext, file_hash, file_size, mtime,
             width, height, phash, shot_time, gps_lat, gps_lon, camera,
             orientation, quality_score, thumb_path, processed_stage)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,
             1)""",
        (str(path), path.name, path.suffix.lower(), fhash,
         st.st_size, st.st_mtime, w, h, phash,
         exif["shot_time"], exif["gps_lat"], exif["gps_lon"], exif["camera"],
         exif["orientation"], quality_score(img), str(thumb_path)))
    return "ok"


def mark_duplicates(conn) -> int:
    """精确重复(同 file_hash) + pHash 近重复(hamming<=8)，保留最大分辨率。"""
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
    for i0 in range(0, len(ids), 512):
        sim = bits[i0:i0 + 512] @ bits.T              # (chunk, N)
        ham = 64.0 - sim
        for ri, row in enumerate(ham):
            for j in np.where((row <= PHASH_DUP_HAMMING) & (ids != ids[i0 + ri]))[0]:
                a, b = int(ids[i0 + ri]), int(ids[j])
                if a == b:
                    continue
                if conn.execute("SELECT is_dup FROM photos WHERE id=?", (b,))
                        .fetchone()["is_dup"]:
                     continue                          # 已经是重复了
                keeper, loser = (a, b) if px[i0 + ri] >= px[j] else (b, a)
                conn.execute("UPDATE photos SET is_dup=1, dup_of=? WHERE id=?",
                             (keeper, loser))
                dup_n += 1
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
            conn.execute(
                "INSERT OR REPLACE INTO photos(path, filename, ext, processed_stage, error)"
                " VALUES(?,?,?,?,?)", (str(p), p.name, p.suffix.lower(), 0, str(e)[:500]))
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
