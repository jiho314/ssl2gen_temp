"""
Quick test to verify imports and basic setup work.
"""

import sys
from pathlib import Path

print("Testing imports...")

try:
    import torch
    print(f"✓ PyTorch {torch.__version__}")
except ImportError as e:
    print(f"✗ PyTorch import failed: {e}")
    sys.exit(1)

try:
    from omegaconf import OmegaConf
    print("✓ OmegaConf")
except ImportError as e:
    print(f"✗ OmegaConf import failed: {e}")
    sys.exit(1)

try:
    import numpy as np
    print(f"✓ NumPy {np.__version__}")
except ImportError as e:
    print(f"✗ NumPy import failed: {e}")
    sys.exit(1)

try:
    sys.path.insert(0, str(Path(__file__).parent))
    from models.denoiser import Denoiser
    print("✓ Denoiser model")
except ImportError as e:
    print(f"✗ Denoiser import failed: {e}")
    sys.exit(1)

try:
    config_path = Path(__file__).parent / "configs" / "debug_config.yaml"
    cfg = OmegaConf.load(config_path)
    print("✓ Config loading")
except Exception as e:
    print(f"✗ Config loading failed: {e}")
    sys.exit(1)

try:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"✓ Device: {device}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
except Exception as e:
    print(f"✗ Device check failed: {e}")
    sys.exit(1)

print("\n" + "="*50)
print("All imports successful!")
print("="*50)
print("\nYou can now run: python train_debug.py")
print("Note: First run will download DINOv2 model weights (~300MB)")
