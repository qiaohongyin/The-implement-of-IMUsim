import torch


print("PyTorch version: {}".format(torch.__version__))
print("CUDA version: {}".format(torch.version.cuda))
print("cuDNN version: {}".format(torch.backends.cudnn.version()))

print(f"cuda.is_available: {torch.cuda.is_available()}")
print(f"cuda.device_count: {torch.cuda.device_count()}")
