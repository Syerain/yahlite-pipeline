"""Stage 2: batch face extraction. Streaming, resumable, GPU.

Reads photos with processed_stage=1 (skips dups), writes faces rows,
sets processed_stage=2.
Usage:
    python src/face_extract.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import config as cfg

cfg.ensure_cuda_dlls()          # 必须先于 onnxruntime/insightface

import cv2                      # noqa: E402
import numpy as np              # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from insightface.app import FaceAnalysis  # noqa: E402

import db                       # noqa: E402


def decode_bgr(path: str) -> np.ndarray:
    """中文路径安全 + EXIF 转正（与 preprocess 的尺寸口径一致）→ BGR。"""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def main(force: bool) -> int:
    t0 = time.perf_counter()
    conn = db.connect()
    db.init_db(conn)
    gate = ">=1" if force else "=1"
    rows = conn.execute(
        "SELECT id, path FROM photos "
        f"WHERE processed_stage{gate} AND is_dup=0 ORDER BY id").fetchall()
    print(f"stage2: {len(rows)} photo(s) to process "
          f"(det_thresh={cfg.DET_THRESH}, force={force})")
    if not rows:
        conn.close()
        return 0

    app = FaceAnalysis(
        name=cfg.FACE_MODEL_NAME,
        root=cfg.INSIGHTFACE_ROOT,
        allowed_modules=cfg.FACE_ALLOWED_MODULES,
        providers=cfg.ORT_PROVIDERS,
    )
    app.prepare(ctx_id=0, det_thresh=cfg.DET_THRESH, det_size=cfg.DET_SIZE)
    app.get(np.zeros((cfg.DET_SIZE[0], cfg.DET_SIZE[1], 3), np.uint8))  # 预热

    n_faces = 0
    n_err = 0
    for i, r in enumerate(rows, 1):
        try:
            img = decode_bgr(r["path"])
            faces = app.get(img)
            # 单张照片一个事务：删除旧 faces、逐张插入、推进阶段三者同生共死。
            # 中途抛异常时 with conn 会回滚，该照片原有 faces 行与 cluster_id
            # 完好无损，processed_stage 也不会前移，下次可安全重试。
            with conn:
                conn.execute("DELETE FROM faces WHERE photo_id=?", (r["id"],))
                for f in faces:
                    x1, y1, x2, y2 = f.bbox.tolist()
                    emb = np.asarray(f.normed_embedding, dtype=np.float32)
                    conn.execute(
                        """INSERT INTO faces(photo_id, bbox, kps, det_score,
                             face_size, embedding, age, gender)
                           VALUES(?,?,?,?,?,?,?,?)""",
                        (r["id"],
                         json.dumps([round(v, 1) for v in (x1, y1, x2, y2)]),
                         json.dumps(np.asarray(f.kps, dtype=float).round(1).tolist()),
                         float(f.det_score),
                         round(((x2 - x1) * (y2 - y1)) ** 0.5, 1),
                         emb.tobytes(),
                         int(round(f.age)) if f.age is not None else None,
                         f.sex))
                conn.execute(
                    "UPDATE photos SET processed_stage=2, updated_at=datetime('now') "
                    "WHERE id=?", (r["id"],))
            n_faces += len(faces)
        except Exception as e:
            n_err += 1
            conn.execute("UPDATE photos SET error=? WHERE id=?",
                         (str(e)[:500], r["id"]))
            print(f"  ERROR {r['path']}: {e}")
        if i % cfg.BATCH_COMMIT == 0 or i == len(rows):
            conn.commit()
            rate = i / (time.perf_counter() - t0)
            print(f"  ...{i}/{len(rows)} photos, {n_faces} faces, {rate:.1f} img/s")

    print(f"\ndone in {time.perf_counter() - t0:.1f}s | faces={n_faces} error={n_err}")
    print("stage counts:", db.stage_counts(conn))
    conn.close()
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true",
                    help="re-extract photos already at processed_stage>=1")
    args = ap.parse_args()
    try:
        sys.exit(main(args.force))
    finally:
        import torch
        torch.cuda.empty_cache()
