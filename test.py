import torch

print("PyTorch 版本:", torch.__version__)
print("CUDA 是否可用:", torch.cuda.is_available())
print("CUDA 版本:", torch.version.cuda)
print("GPU 设备数量:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("GPU 设备名称:", torch.cuda.get_device_name(0))
else:
    print("GPU 不可用，请检查驱动和 PyTorch 安装。")
