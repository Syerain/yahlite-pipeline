"""Stage 5-lite: SigLIP2 scene embeddings for every photo (resumable).

用途: 紧套图检测(套图相册 / 人脸聚类 must-link 证据), 将来阶段5主题标签直接复用。
向量: 1152 维 fp16 BLOB 存 photos.scene_emb (约 2.3KB/张)。
Usage:
    python src/scene_embed.py
"""
from __future__ import annotations

import sys
import time
import argparse
from pathlib import Path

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


PROMPTS_POS = [
    "a photo of a person",
    "a portrait photo of a person",
    "people in a photo",
    "a person seen from behind",
    "a side profile of a person",
    "a group of people posing together",
]
PROMPTS_NEG = [
    "a landscape without people",
    "a building or street without people",
    "food on a table",
    "a screenshot of text",
    "an animal",
    "a car or object without people",
    "scenery without people",
]


def person_pass(conn, model, processor) -> int:
    """零样本人像分流: 场景向量对文本提示打分, 覆盖侧脸/背影(无人脸检出)案例。"""
    rows = conn.execute(
        "SELECT id, scene_emb FROM photos WHERE scene_emb IS NOT NULL").fetchall()
    if not rows:
        print("person-score: no scene embeddings (run embed pass first)")
        return 1
    with torch.no_grad():
        def tembs(prompts):
            inp = processor(text=prompts, return_tensors="pt",
                            padding="max_length", truncation=True)
            inp = {k: (v.to("cuda", torch.float16) if v.is_floating_point()
                       else v.to("cuda")) for k, v in inp.items()}
            out = model.get_text_features(**inp)
            if not torch.is_tensor(out):
                out = getattr(out, "text_embeds", None) or getattr(out, "pooler_output")
            return torch.nn.functional.normalize(out.float(), dim=-1).cpu()
        tp = tembs(PROMPTS_POS)
        tn = tembs(PROMPTS_NEG)
        for r in rows:
            e = np.frombuffer(r["scene_emb"], dtype=np.float16).astype(np.float32)
            pos = float((tp @ e).max())
            neg = float((tn @ e).max())
            conn.execute("UPDATE photos SET person_score=?, has_person=? WHERE id=?",
                         (round(pos, 4), int(pos > neg), r["id"]))
    conn.commit()
    scored = conn.execute(
        "SELECT filename, person_score, has_person FROM photos "
        "WHERE person_score IS NOT NULL ORDER BY person_score DESC").fetchall()
    print(f"person-score: {len(scored)} photo(s)")
    print("  top-8 (最像人像):")
    for r in scored[:8]:
        print(f"    {r['person_score']:.3f} {'P' if r['has_person'] else '-'} {r['filename']}")
    print("  bottom-5 (最不像人像):")
    for r in scored[-5:]:
        print(f"    {r['person_score']:.3f} {'P' if r['has_person'] else '-'} {r['filename']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--person-score", action="store_true",
                    help="零样本人像分流打分(需先完成嵌入)")
    args = ap.parse_args()

    conn = db.connect()
    db.init_db(conn)

    print(f"loading model: {MODEL_ID}")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = (AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.float16)
             .eval().to("cuda"))

    if args.person_score:
        rc = person_pass(conn, model, processor)
        conn.close()
        return rc

    rows = conn.execute(
        "SELECT id, thumb_path, path FROM photos "
        "WHERE scene_emb IS NULL ORDER BY id").fetchall()
    print(f"scene embed: {len(rows)} photo(s) pending")
    if not rows:
        conn.close()
        return 0

    n = 0
    bad = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for i0 in range(0, len(rows), BATCH):
            chunk = rows[i0:i0 + BATCH]
            pairs = []
            for r in chunk:
                p = r["thumb_path"] or r["path"]
                try:
                    pairs.append((r, Image.open(str(p)).convert("RGB")))
                except Exception:
                    bad += 1
            if not pairs:
                continue
            imgs = [im for _, im in pairs]
            inputs = processor(images=imgs, return_tensors="pt")
            inputs = {k: (v.to("cuda", torch.float16) if v.is_floating_point()
                          else v.to("cuda")) for k, v in inputs.items()}
            feats = model.get_image_features(**inputs)
            if hasattr(feats, "pooler_output"):   # transformers 5.x 返回输出对象
                feats = feats.pooler_output
            feats = feats / feats.norm(dim=-1, keepdim=True)
            for (r, _), f in zip(pairs, feats):
                blob = f.float().cpu().numpy().astype(np.float16).tobytes()
                conn.execute("UPDATE photos SET scene_emb=? WHERE id=?",
                             (blob, r["id"]))
            conn.commit()
            n += len(pairs)
            rate = n / (time.perf_counter() - t0)
            print(f"  ...{n}/{len(rows)} ({rate:.1f} img/s)")
    print(f"done (bad={bad})")
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
