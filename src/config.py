"""yah!lite labeling pipeline - central configuration."""
from __future__ import annotations

import os
from pathlib import Path

# ---------- paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# 任务级输入源可用环境变量 YAHLITE_INPUT 覆盖 (例: H:\GLs-Ultra24\AIRSILK)
INPUT_DIR = Path(os.environ.get("YAHLITE_INPUT")
                 or (PROJECT_ROOT / "input"))
DATA_DIR = PROJECT_ROOT / "data"
THUMBS_DIR = DATA_DIR / "thumbnails"
LOGS_DIR = PROJECT_ROOT / "logs"
DB_PATH = DATA_DIR / "photos.db"

# ---------- face stage ----------
INSIGHTFACE_ROOT = str(Path.home() / ".insightface")
# antelopev2: glintr100(R100, GlintAsia 亚洲人脸训练集)，对美颜/亚洲域判别力
# 显著强于 buffalo_l 的 w600k_r50(R50, WebFace 以西方名人为主)。
# 首次使用自动下载 ~280MB 到 INSIGHTFACE_ROOT/models/antelopev2
# (注意: 该 zip 解压后带嵌套目录, 需把 onnx 上移一层)
FACE_MODEL_NAME = "antelopev2"
# FACE_MODEL_NAME = "buffalo_l"   # 旧基线，留作回退

# 只加载流水线需要的 3 个模型（检测+识别+年龄性别）
FACE_ALLOWED_MODULES = ["detection", "recognition", "genderage"]
ORT_PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]

DET_THRESH = 0.5        # 检测置信度阈值
DET_SIZE = (640, 640)   # 检测器输入尺寸
FACE_MIN_PX = 64.0      # 人脸最小可用尺寸 sqrt(面积)，小于则不参与聚类
EMBED_DIM = 512

BATCH_COMMIT = 100      # DB 批量提交粒度（张/次）

# ---------- clustering (stage 3) ----------
DET_SCORE_MIN = 0.5       # 参与聚类的最低检测分（与 DET_THRESH 同源，语义独立便于分开调）
CLUSTER_SIM = 0.65        # 校准定稿: antelopev2 + 平均链接下 P=1.0 平台 [0.64,0.68] 的中点
ATTACH_SIM = 0.58         # 噪声吸附阈值: 与簇平均相似度达标即归入(<=0 关闭); 校准灵活项 --attach
SET_SIM_TIGHT = 0.90      # 紧套图判定: 照片场景向量余弦 >= 此值 => 同一套图
SET_PAIR_SIM = 0.55       # 同紧套图内噪声-噪声配对的人脸相似度门槛; 校准灵活项 --pair
FACE_FLOOR = 0.45         # 套图归簇的人脸相似度下限: 低于此值即使同紧套图也不吸附(防跨人误吸)
MERGE_SIM = 0.50          # 第二遍质心合并阈值（更宽松，修复过分裂）
DBSCAN_MIN_SAMPLES = 3    # 实测@0.65: ms=3 => P=1.000/R=0.935; ms=2 => P=0.924(有误并) 故取3
SCAN_SIMS = (0.60, 0.65, 0.70, 0.75, 0.80)   # --scan 扫描集（美颜域上移）
WEAK_LINK_SIM = 0.50      # 簇内最小成对相似度低于此值 => 弱链 ⚠️（疑似混合簇）
FACES_DIR = DATA_DIR / "faces"               # 复核页用的人脸裁剪图
WEBUI_PORT = 8766         # 人物复核工作台端口 (8765 已被 semi-paperless-note 占用)
GROUP_BATCH = "EE"        # 组别批次码(两位大写字母, 开发期固定 EE)
GROUP_DIGITS = 5          # 组别数字编码位数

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


def is_image(p: Path) -> bool:
    return p.suffix.lower() in _IMG_EXTS
