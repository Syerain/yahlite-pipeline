"""Stage 5-lite: SigLIP2 scene embeddings for every photo (resumable).

用途: 紧套图检测(套图相册 / 人脸聚类 must-link 证据), 将来阶段5主题标签直接复用。
向量: 1152 维 fp16 BLOB 存 photos.scene_emb (约 2.3KB/张)。
Usage:
    python src/scene_embed.py
"""
from __future__ import annotations

import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import config as cfg
import db

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

MODEL_ID = "google/siglip2-so400m-patch14-384"
BATCH = 16

_local = cfg.PROJECT_ROOT / "models" / "siglip2-so400m-patch14-384"
if _local.exists():                     # 手动下载的官方权重优先
    MODEL_ID = str(_local)


def main() -> int:
    conn = db.connect()
    db.init_db(conn)
    rows = conn.execute(
        "SELECT id, thumb_path, path FROM photos "
        "WHERE scene_emb IS NULL ORDER BY id").fetchall()
    print(f"scene embed: {len(rows)} photo(s) pending")
    if not rows:
        conn.close()
        return 0

    print(f"loading model: {MODEL_ID}")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = (AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.float16)
             .eval().to("cuda"))
    n = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for i0 in range(0, len(rows), BATCH):
            chunk = rows[i0:i0 + BATCH]
            imgs = []
            for r in chunk:
                p = r["thumb_path"] or r["path"]
                imgs.append(Image.open(str(p)).convert("RGB"))
            inputs = processor(images=imgs, return_tensors="pt")
            inputs = {k: v.to("cuda", torch.float16) for k, v in inputs.items()}
            feats = model.get_image_features(**inputs)
            if hasattr(feats, "pooler_output"):   # transformers 5.x 返回输出对象
                feats = feats.pooler_output
            feats = feats / feats.norm(dim=-1, keepdim=True)
            for r, f in zip(chunk, feats):
                blob = f.float().cpu().numpy().astype(np.float16).tobytes()
                conn.execute("UPDATE photos SET scene_emb=? WHERE id=?",
                             (blob, r["id"]))
            conn.commit()
            n += len(chunk)
            rate = n / (time.perf_counter() - t0)
            print(f"  ...{n}/{len(rows)} ({rate:.1f} img/s)")
    print("done")
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
