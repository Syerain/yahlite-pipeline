"""Smoke test: real image -> detect -> align -> 512-d embedding -> age/gender.

Usage:
    python src/verify_face.py                # run on every image in input/
    python src/verify_face.py <image path>   # run on one image
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # 防 GBK 控制台乱码

import config as cfg

cfg.ensure_cuda_dlls()   # 硬约束：必须先于 onnxruntime / insightface 导入

import cv2                                # noqa: E402
import numpy as np                        # noqa: E402
from insightface.app import FaceAnalysis  # noqa: E402


def read_image(path: Path) -> np.ndarray:
    # cv2.imread 在 Windows 上无法读中文路径 -> 手动解码
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot decode image: {path}")
    return img


def main() -> int:
    cfg.create_dirs()
    if len(sys.argv) > 1:
        targets = [Path(sys.argv[1])]
    else:
        targets = ([p for p in cfg.INPUT_DIR.iterdir() if cfg.is_image(p)]
                   if cfg.INPUT_DIR.exists() else [])
        targets.sort()
    if not targets or not targets[0].exists():
        print("No test image. Put 1-2 face photos into input/, or run:")
        print("    python src/verify_face.py <image>")
        return 1

    t0 = time.perf_counter()
    app = FaceAnalysis(
        name=cfg.FACE_MODEL_NAME,
        root=cfg.INSIGHTFACE_ROOT,
        allowed_modules=cfg.FACE_ALLOWED_MODULES,
        providers=cfg.ORT_PROVIDERS,
    )
    app.prepare(ctx_id=0, det_thresh=cfg.DET_THRESH, det_size=cfg.DET_SIZE)
    print(f"models loaded in {time.perf_counter() - t0:.1f}s")

    providers = app.det_model.session.get_providers()
    print("active providers:", providers)
    gpu_ok = providers[0] == "CUDAExecutionProvider"
    if not gpu_ok:
        print("!! WARNING: CUDA provider is NOT active (fell back to CPU)")

    total_faces = 0
    for p in targets:
        try:
            t1 = time.perf_counter()
            img = read_image(p)
            load_ms = (time.perf_counter() - t1) * 1000
            t1 = time.perf_counter()
            faces = app.get(img)
            infer_ms = (time.perf_counter() - t1) * 1000
            h, w = img.shape[:2]
            print(f"\n{p.name}  ({w}x{h}, decode {load_ms:.0f}ms, infer {infer_ms:.0f}ms)")
            if not faces:
                print("  no face detected")
                continue
            for i, f in enumerate(faces):
                x1, y1, x2, y2 = f.bbox.tolist()
                size = ((x2 - x1) * (y2 - y1)) ** 0.5
                emb = f.normed_embedding
                print(f"  face[{i}] score={f.det_score:.3f} "
                      f"bbox=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}) size={size:.0f}px "
                      f"sex={f.sex} age={f.age:.0f} "
                      f"emb={emb.shape} L2norm={np.linalg.norm(emb):.3f}")
                total_faces += 1
        except Exception as e:
            print(f"ERROR on {p}: {e}")

    print(f"\nsummary: {len(targets)} image(s), {total_faces} face(s), "
          f"gpu={'OK' if gpu_ok else 'FALLBACK-CPU'}")
    return 0 if gpu_ok and total_faces > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
