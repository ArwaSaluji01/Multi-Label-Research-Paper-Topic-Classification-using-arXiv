import sys
import platform
import importlib.metadata

import torch
import transformers
import datasets
import sklearn
import pandas
import numpy


def main():
    print("=" * 65)
    print("ARXIV MULTI-LABEL CLASSIFICATION")
    print("ENVIRONMENT VERIFICATION")
    print("=" * 65)

    print(f"\nPython: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")

    print("\nLibrary versions:")

    libraries = {
        "PyTorch": torch.__version__,
        "Transformers": transformers.__version__,
        "Datasets": datasets.__version__,
        "Scikit-learn": sklearn.__version__,
        "Pandas": pandas.__version__,
        "NumPy": numpy.__version__,
    }

    for name, version in libraries.items():
        print(f"{name}: {version}")

    print("\nCompute configuration:")

    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")

    if cuda_available:
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")

        memory = (
            torch.cuda.get_device_properties(0).total_memory
            / 1024**3
        )

        print(f"GPU memory: {memory:.2f} GB")
        device = torch.device("cuda")
    else:
        print("GPU unavailable. Using CPU.")
        device = torch.device("cpu")

    print(f"Selected device: {device}")

    print("\nTensor computation test:")

    x = torch.randn(3, 3, device=device)
    y = torch.matmul(x, x.T)

    assert y.shape == (3, 3)

    print("Tensor computation successful.")

    print("\nPackage installation test:")

    try:
        import yaml
        print(f"PyYAML: {yaml.__version__}")
    except ImportError:
        print("PyYAML is missing.")
        raise

    print("\n" + "=" * 65)
    print("ENVIRONMENT VERIFICATION PASSED")
    print("=" * 65)


if __name__ == "__main__":
    main()