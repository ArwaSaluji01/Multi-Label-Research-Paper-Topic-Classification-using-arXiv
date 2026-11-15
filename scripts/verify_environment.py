import sys
import platform

import torch
import transformers
import datasets
import sklearn
import pandas
import numpy

print("=" * 60)
print("ARXIV MULTI-LABEL CLASSIFICATION")
print("ENVIRONMENT VERIFICATION")
print("=" * 60)

print(f"\nPython: {sys.version}")
print(f"Platform: {platform.platform()}")

print("\nLibrary versions:")
print(f"PyTorch: {torch.__version__}")
print(f"Transformers: {transformers.__version__}")
print(f"Datasets: {datasets.__version__}")
print(f"Scikit-learn: {sklearn.__version__}")
print(f"Pandas: {pandas.__version__}")
print(f"NumPy: {numpy.__version__}")

print("\nCompute configuration:")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(
        f"GPU memory: "
        f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
    )
    device = torch.device("cuda")
else:
    print("Using CPU")
    device = torch.device("cpu")

print(f"Selected device: {device}")

print("\nPyTorch tensor test:")

x = torch.randn(3, 3, device=device)
y = torch.matmul(x, x.T)

print(y)
print("\nTensor computation successful.")

print("\n" + "=" * 60)
print("ENVIRONMENT VERIFICATION PASSED")
print("=" * 60)