"""
Create a side-by-side comparison of original and sampled images.
"""

from pathlib import Path
from PIL import Image
import sys

def create_comparison(original_path, sampled_path, output_path):
    """Create a side-by-side comparison image."""
    # Load images
    img1 = Image.open(original_path)
    img2 = Image.open(sampled_path)

    # Create side-by-side image
    width = img1.width + img2.width
    height = max(img1.height, img2.height)

    comparison = Image.new('RGB', (width, height), (255, 255, 255))
    comparison.paste(img1, (0, 0))
    comparison.paste(img2, (img1.width, 0))

    # Save
    comparison.save(output_path)
    print(f"✓ Created comparison: {output_path}")


def main():
    debug_dir = Path(__file__).parent / "debug_outputs"

    original = debug_dir / "original_image.png"
    sampled = debug_dir / "sampled_image.png"
    comparison = debug_dir / "comparison.png"

    if not original.exists():
        print(f"✗ Original image not found: {original}")
        print("Run train_debug.py first to generate images.")
        sys.exit(1)

    if not sampled.exists():
        print(f"✗ Sampled image not found: {sampled}")
        print("Run train_debug.py first to generate images.")
        sys.exit(1)

    print("Creating comparison image...")
    create_comparison(original, sampled, comparison)

    print(f"\nImages:")
    print(f"  Original:   {original}")
    print(f"  Sampled:    {sampled}")
    print(f"  Comparison: {comparison}")


if __name__ == "__main__":
    main()
