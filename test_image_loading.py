"""
Quick test to verify ImageNet image loading works.
"""

from pathlib import Path
from PIL import Image
import torchvision.transforms as transforms
import torch
from omegaconf import OmegaConf

print("="*50)
print("Testing ImageNet Image Loading")
print("="*50)

# Load config
config_path = Path(__file__).parent / "configs" / "debug_config.yaml"
cfg = OmegaConf.load(config_path)

imagenet_path = Path(cfg.data.imagenet_dir)
print(f"\nImageNet path: {imagenet_path}")
print(f"Exists: {imagenet_path.exists()}")

# Get first class folder
class_folders = sorted([d for d in imagenet_path.iterdir() if d.is_dir()])
print(f"\nTotal classes found: {len(class_folders)}")
print(f"First 5 classes: {[c.name for c in class_folders[:5]]}")

# Load first image from first class
class_folder = class_folders[0]
image_files = list(class_folder.glob("*.JPEG"))[:5]
print(f"\nUsing class: {class_folder.name}")
print(f"Images in class: {len(list(class_folder.glob('*.JPEG')))}")
print(f"First image: {image_files[0].name}")

# Load and process
img = Image.open(image_files[0]).convert('RGB')
print(f"\nOriginal image size: {img.size}")

transform = transforms.Compose([
    transforms.Resize(cfg.data.img_size),
    transforms.CenterCrop(cfg.data.img_size),
    transforms.ToTensor(),
])

img_tensor = transform(img).unsqueeze(0)
print(f"Processed tensor shape: {img_tensor.shape}")
print(f"Value range: [{img_tensor.min():.3f}, {img_tensor.max():.3f}]")

print("\n" + "="*50)
print("✓ Image loading works correctly!")
print("="*50)
print("\nYou can now run: python train_debug.py")
