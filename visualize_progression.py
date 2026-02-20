"""
Create a visualization showing sample progression during training.
"""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import sys


def create_progression_grid(debug_dir, output_path, max_samples=8):
    """Create a grid showing sample progression over training."""

    # Get all sample files
    sample_files = sorted(debug_dir.glob("sample_iter_*.png"))

    if not sample_files:
        print("No intermediate samples found. Training may not have sampled yet.")
        return False

    # Limit number of samples
    if len(sample_files) > max_samples:
        # Sample evenly across training
        indices = [int(i * len(sample_files) / max_samples) for i in range(max_samples)]
        sample_files = [sample_files[i] for i in indices]

    print(f"Creating progression grid with {len(sample_files)} samples...")

    # Load images
    images = [Image.open(f) for f in sample_files]
    img_width, img_height = images[0].size

    # Calculate grid dimensions (prefer horizontal layout)
    n_samples = len(images)
    if n_samples <= 4:
        cols = n_samples
        rows = 1
    else:
        cols = 4
        rows = (n_samples + cols - 1) // cols

    # Add space for labels
    label_height = 30
    grid_width = cols * img_width
    grid_height = rows * (img_height + label_height)

    # Create grid
    grid = Image.new('RGB', (grid_width, grid_height), (255, 255, 255))
    draw = ImageDraw.Draw(grid)

    # Try to use a font, fallback to default if not available
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    except:
        font = ImageFont.load_default()

    # Place images
    for idx, (img, sample_file) in enumerate(zip(images, sample_files)):
        row = idx // cols
        col = idx % cols

        x = col * img_width
        y = row * (img_height + label_height)

        # Paste image
        grid.paste(img, (x, y))

        # Extract iteration number from filename
        iter_num = sample_file.stem.split('_')[-1]
        label = f"Iter {iter_num}"

        # Draw label
        bbox = draw.textbbox((0, 0), label, font=font)
        text_width = bbox[2] - bbox[0]
        text_x = x + (img_width - text_width) // 2
        text_y = y + img_height + 5

        draw.text((text_x, text_y), label, fill=(0, 0, 0), font=font)

    # Save
    grid.save(output_path)
    print(f"✓ Saved progression grid: {output_path}")
    return True


def create_comparison_with_original(debug_dir, output_path):
    """Create comparison: original -> samples -> final."""

    original = debug_dir / "original_image.png"
    final = debug_dir / "sampled_final.png"

    if not original.exists():
        print(f"✗ Original image not found: {original}")
        return False

    if not final.exists():
        print(f"✗ Final sample not found: {final}")
        return False

    # Get a few intermediate samples
    sample_files = sorted(debug_dir.glob("sample_iter_*.png"))

    images = [Image.open(original)]

    # Add a few intermediate samples
    if sample_files:
        if len(sample_files) <= 3:
            images.extend([Image.open(f) for f in sample_files])
        else:
            # Pick first, middle, and last
            indices = [0, len(sample_files) // 2, len(sample_files) - 1]
            images.extend([Image.open(sample_files[i]) for i in indices])

    images.append(Image.open(final))

    # Create horizontal strip
    img_width, img_height = images[0].size
    label_height = 30

    strip_width = len(images) * img_width
    strip_height = img_height + label_height

    strip = Image.new('RGB', (strip_width, strip_height), (255, 255, 255))
    draw = ImageDraw.Draw(strip)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    except:
        font = ImageFont.load_default()

    labels = ["Original"] + [f"Training" for _ in range(len(images) - 2)] + ["Final"]

    for idx, (img, label) in enumerate(zip(images, labels)):
        x = idx * img_width

        strip.paste(img, (x, 0))

        bbox = draw.textbbox((0, 0), label, font=font)
        text_width = bbox[2] - bbox[0]
        text_x = x + (img_width - text_width) // 2
        text_y = img_height + 5

        draw.text((text_x, text_y), label, fill=(0, 0, 0), font=font)

    strip.save(output_path)
    print(f"✓ Saved comparison strip: {output_path}")
    return True


def main():
    debug_dir = Path(__file__).parent / "debug_outputs"

    if not debug_dir.exists():
        print(f"✗ Debug output directory not found: {debug_dir}")
        print("Run train_debug.py first to generate samples.")
        sys.exit(1)

    print("="*50)
    print("Creating Training Progression Visualizations")
    print("="*50)

    # Create progression grid
    success1 = create_progression_grid(
        debug_dir,
        debug_dir / "progression_grid.png",
        max_samples=8
    )

    # Create comparison strip
    success2 = create_comparison_with_original(
        debug_dir,
        debug_dir / "progression_comparison.png"
    )

    if success1 or success2:
        print("\n" + "="*50)
        print("✓ Visualization complete!")
        print("="*50)
        print(f"\nGenerated files in {debug_dir}:")
        if success1:
            print(f"  - progression_grid.png")
        if success2:
            print(f"  - progression_comparison.png")
    else:
        print("\n✗ No visualizations created. Check if samples exist.")


if __name__ == "__main__":
    main()
