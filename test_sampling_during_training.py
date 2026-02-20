"""
Quick test to demonstrate sampling during training.
Creates fake samples to show the progression visualization.
"""

from pathlib import Path
import torch
import torchvision.transforms as transforms
import numpy as np

print("Creating demo samples to test visualization...")

output_dir = Path(__file__).parent / "debug_outputs"
output_dir.mkdir(exist_ok=True)

# Create original image
original = torch.rand(3, 224, 224)
transforms.ToPILImage()(original).save(output_dir / "original_image.png")
print(f"✓ Created original_image.png")

# Create progression samples (simulating training)
iterations = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]

for iter_num in iterations:
    # Create progressively better samples (gradually shift from noise to original)
    progress = iter_num / 10000.0
    sample = original * progress + torch.rand(3, 224, 224) * (1 - progress)
    sample = torch.clamp(sample, 0, 1)

    filename = output_dir / f"sample_iter_{iter_num:06d}.png"
    transforms.ToPILImage()(sample).save(filename)
    print(f"✓ Created {filename.name}")

# Create final sample
final = original * 0.9 + torch.rand(3, 224, 224) * 0.1
final = torch.clamp(final, 0, 1)
transforms.ToPILImage()(final).save(output_dir / "sampled_final.png")
print(f"✓ Created sampled_final.png")

print("\n" + "="*50)
print("Demo samples created!")
print("="*50)
print(f"\nNow run:")
print(f"  python visualize_progression.py")
print(f"\nTo see the progression visualization.")
