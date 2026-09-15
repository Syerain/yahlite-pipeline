"""yah!lite labeling pipeline - central configuration."""
from __future__ import annotations

import os
from pathlib import Path
 
# ---------- paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
INPUT_DIR = PROJECT_ROOT / "input"
THUMBS_DIR = DATA_DIR / "thumbnails"
LOGS_DIR = PROJECT_ROOT / "logs"
DB_PATH = DATA_DIR / "photos.db"

# ---------- face stage ----------
INSIGHTFACE_ROOT = str(Path.home() / ".insightface")
FACE_MODEL_NAME = "buffalo_l"

# 只加载流水线需要的 3 个模型（检测+识别+年龄性别）。
# 两个关键点模型用不上，白占显存和加载时间。
FACE_ALLOWED_MODULES = ["detection", "recognition", "genderage"]
ORT_PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]

DET_THRESH = 0.5        # 检测置信度阈值
DET_SIZE = (640, 640)   # 检测器输入尺寸，buffalo_l 的标准值
FACE_MIN_PX = 64.0      # 人脸最小可用尺寸 sqrt(面积)，小于则不参与聚类
EMBED_DIM = 512

BATCH_COMMIT = 100      # DB 批量提交粒度（张/次）

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
IMAGE_EXTS = sorted(_IMG_EXTS)

_dll_ready = False


def ensure_cuda_dlls() -> None:
    """让 torch 自带的 CUDA/cuDNN DLL 对 onnxruntime 可见。

    必须在本进程中第一次 import onnxruntime / insightface 之前调用。
    onnxruntime-gpu 1.19.x 是 CUDA 12 构建，会按名字加载
    cudart64_12.dll / cublas64_12.dll / cudnn64_9.dll，
    这些 DLL 只在 torch\\lib 里，不在系统 PATH 上。
    """
    global _dll_ready
    if _dll_ready:
        return
    import torch

    lib_dir = os.path.join(torch.__path__[0], "lib")
    os.add_dll_directory(lib_dir)
    os.environ["PATH"] = lib_dir + os.pathsep + os.environ.get("PATH", "")
    _dll_ready = True


def create_dirs() -> None:
    for d in (DATA_DIR, THUMBS_DIR, LOGS_DIR, INPUT_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ---------- clustering (stage 3) ----------
DET_SCORE_MIN = 0.5       # 参与聚类的最低检测分（与 DET_THRESH 同源，语义独立便于分开调）
CLUSTER_SIM = 0.60        # 第一遍 DBSCAN：余弦相似度阈值（eps=sqrt(2-2*sim)）
MERGE_SIM = 0.50          # 第二遍质心合并阈值（更宽松，修复过分裂）
DBSCAN_MIN_SAMPLES = 2    # 小样本用 2；全量建议 3
SCAN_SIMS = (0.50, 0.55, 0.60, 0.65, 0.70)   # --scan 扫描集
FACES_DIR = DATA_DIR / "faces"               # 复核页用的人脸裁剪图


def is_image(p: Path) -> bool:
    return p.suffix.lower() in _IMG_EXTS
