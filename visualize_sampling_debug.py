"""
Visualize the patch generation process step by step.
Shows which patches are generated at each iteration.
"""

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import torchvision.transforms as transforms
import sys

sys.path.insert(0, str(Path(__file__).parent))


def tensor_to_pil(tensor):
    """Convert tensor [C, H, W] or [B, C, H, W] to PIL Image."""
    if tensor.ndim == 4:
        tensor = tensor[0]
    tensor = torch.clamp(tensor, 0, 1)
    return transforms.ToPILImage()(tensor.cpu())


def create_mask_overlay(image, mask, token_size=16, color=(255, 0, 0), alpha=0.5):
    """
    Create an overlay showing which patches are masked (not yet generated).

    Args:
        image: PIL Image
        mask: [seq_len] tensor, 1 = masked (not generated), 0 = generated
        token_size: number of patches per side
        color: RGB color for masked regions
        alpha: transparency
    """
    img_array = np.array(image).astype(float)
    h, w = img_array.shape[:2]
    patch_h, patch_w = h // token_size, w // token_size

    mask_2d = mask.reshape(token_size, token_size).numpy()

    for i in range(token_size):
        for j in range(token_size):
            if mask_2d[i, j] > 0.5:  # Masked
                y_start, y_end = i * patch_h, (i + 1) * patch_h
                x_start, x_end = j * patch_w, (j + 1) * patch_w

                # Blend with color
                img_array[y_start:y_end, x_start:x_end] = (
                    (1 - alpha) * img_array[y_start:y_end, x_start:x_end] +
                    alpha * np.array(color)
                )

    return Image.fromarray(img_array.astype(np.uint8))


def highlight_new_patches(image, newly_generated_mask, token_size=16, color=(0, 255, 0), border_width=2):
    """
    Highlight newly generated patches with a border.

    Args:
        image: PIL Image
        newly_generated_mask: [seq_len] tensor, 1 = newly generated this iter
        token_size: number of patches per side
        color: RGB color for border
        border_width: width of highlight border
    """
    img = image.copy()
    draw = ImageDraw.Draw(img)
    h, w = img.size[1], img.size[0]
    patch_h, patch_w = h // token_size, w // token_size

    mask_2d = newly_generated_mask.reshape(token_size, token_size).numpy()

    for i in range(token_size):
        for j in range(token_size):
            if mask_2d[i, j] > 0.5:
                y_start, y_end = i * patch_h, (i + 1) * patch_h
                x_start, x_end = j * patch_w, (j + 1) * patch_w

                # Draw rectangle border
                for b in range(border_width):
                    draw.rectangle(
                        [x_start + b, y_start + b, x_end - b - 1, y_end - b - 1],
                        outline=color
                    )

    return img


def create_generation_order_viz(orders, token_size=16, img_size=224):
    """
    Create a visualization of the generation order.
    Early patches are darker, later patches are lighter.
    """
    order_2d = np.zeros((token_size, token_size))

    for idx, pos in enumerate(orders[0].numpy()):
        row = pos // token_size
        col = pos % token_size
        order_2d[row, col] = idx

    # Normalize to 0-255
    order_2d = (order_2d / order_2d.max() * 255).astype(np.uint8)

    # Resize to image size
    order_img = Image.fromarray(order_2d, mode='L')
    order_img = order_img.resize((img_size, img_size), Image.NEAREST)

    return order_img


def visualize_intermediates(intermediates, output_dir, original_image=None, token_size=16):
    """
    Create visualizations for each intermediate state.

    Args:
        intermediates: List of dicts from sample_debug
        output_dir: Path to save visualizations
        original_image: Optional original image tensor for comparison
        token_size: Number of patches per side
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    print(f"\nVisualizing {len(intermediates)} intermediate states...")

    # Save generation order
    if 'orders' in intermediates[0]:
        order_viz = create_generation_order_viz(intermediates[0]['orders'], token_size)
        order_viz.save(output_dir / "generation_order.png")
        print(f"  Saved: generation_order.png")

    all_images = []

    for i, state in enumerate(intermediates):
        iter_num = state['iter']
        image = tensor_to_pil(state['image'])
        mask = state['mask'][0] if state['mask'].ndim > 1 else state['mask']
        num_gen = state['num_generated']

        # Create different visualizations
        # 1. Raw generated image
        image.save(output_dir / f"iter_{iter_num:03d}_raw.png")

        # 2. Image with mask overlay (red = not yet generated)
        masked_img = create_mask_overlay(image, mask, token_size, color=(255, 0, 0), alpha=0.4)
        masked_img.save(output_dir / f"iter_{iter_num:03d}_masked.png")

        # 3. Image with newly generated patches highlighted (green border)
        if 'newly_generated_mask' in state:
            new_mask = state['newly_generated_mask'][0] if state['newly_generated_mask'].ndim > 1 else state['newly_generated_mask']
            highlighted = highlight_new_patches(image, new_mask, token_size, color=(0, 255, 0))
            highlighted.save(output_dir / f"iter_{iter_num:03d}_new.png")

        all_images.append({
            'iter': iter_num,
            'raw': image,
            'masked': masked_img,
            'num_generated': num_gen,
        })

        if iter_num >= 0:
            num_new = state.get('num_new_this_iter', 0)
            print(f"  Iter {iter_num:3d}: {num_gen:3d}/{token_size*token_size} patches generated (+{num_new} new)")

    # Create summary grid
    create_summary_grid(all_images, output_dir / "sampling_progression.png", original_image, token_size)

    print(f"\nAll visualizations saved to: {output_dir}")


def create_summary_grid(all_images, output_path, original_image=None, token_size=16, max_cols=8):
    """Create a grid showing the sampling progression."""
    n_images = len(all_images)
    if n_images == 0:
        return

    img_size = all_images[0]['raw'].size[0]
    label_height = 30

    # Calculate grid dimensions
    cols = min(n_images, max_cols)
    rows = (n_images + cols - 1) // cols

    # Add row for original if provided
    if original_image is not None:
        rows += 1

    grid_width = cols * img_size
    grid_height = rows * (img_size + label_height)

    grid = Image.new('RGB', (grid_width, grid_height), (255, 255, 255))
    draw = ImageDraw.Draw(grid)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except:
        font = ImageFont.load_default()

    # Add original image in first row if provided
    start_row = 0
    if original_image is not None:
        orig_pil = tensor_to_pil(original_image)
        grid.paste(orig_pil, (0, 0))
        draw.text((5, img_size + 5), "Original", fill=(0, 0, 0), font=font)
        start_row = 1

    # Add intermediate images
    for idx, img_data in enumerate(all_images):
        row = idx // cols + start_row
        col = idx % cols

        x = col * img_size
        y = row * (img_size + label_height)

        grid.paste(img_data['masked'], (x, y))

        # Label
        iter_num = img_data['iter']
        num_gen = img_data['num_generated']
        label = f"Iter {iter_num}: {num_gen}/{token_size*token_size}"
        draw.text((x + 5, y + img_size + 5), label, fill=(0, 0, 0), font=font)

    grid.save(output_path)
    print(f"  Saved summary grid: {output_path}")


def run_debug_sampling(model, classes, output_dir, num_iter=64, denoiser_step=10,
                       cfg_scale=1.0, original_image=None, token_size=16, save_every=4):
    """
    Run debug sampling and create visualizations.

    Args:
        model: The DinoGen model
        classes: Class tensor
        output_dir: Where to save outputs
        num_iter: Number of AR iterations
        denoiser_step: Denoiser steps per iteration
        cfg_scale: CFG scale
        original_image: Optional original image for comparison
        token_size: Number of patches per side
        save_every: Save every N iterations
    """
    print("\n" + "="*50)
    print("Running Debug Sampling")
    print("="*50)

    model.eval()
    with torch.no_grad():
        final_image, intermediates = model.sample_debug(
            bsz=1,
            num_iter=num_iter,
            denoiser_step=denoiser_step,
            cfg_scale=cfg_scale,
            classes=classes,
            progress=True,
            save_every=save_every,
        )

    visualize_intermediates(
        intermediates,
        output_dir,
        original_image=original_image,
        token_size=token_size
    )

    return final_image, intermediates


if __name__ == "__main__":
    # This will be called from train_debug.py
    print("This module provides debug visualization utilities.")
    print("Import and use run_debug_sampling() from your training script.")
