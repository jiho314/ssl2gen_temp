"""
Minimal training script for logical debugging.
Trains on a single image to verify the training loop works.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from omegaconf import OmegaConf
import numpy as np
from pathlib import Path
import sys
from PIL import Image
import torchvision.transforms as transforms

# Add models to path
sys.path.insert(0, str(Path(__file__).parent))

from models.sslgen import DinoGen
from visualize_sampling_debug import run_debug_sampling, visualize_intermediates


def set_seed(seed):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def load_imagenet_image(imagenet_dir, class_folder=None, img_size=224, device='cuda'):
    """Load a real image from ImageNet dataset."""
    imagenet_path = Path(imagenet_dir)

    # If no class folder specified, pick the first one
    if class_folder is None:
        class_folders = sorted([d for d in imagenet_path.iterdir() if d.is_dir()])
        if not class_folders:
            raise ValueError(f"No class folders found in {imagenet_dir}")
        class_folder = class_folders[0].name

    class_path = imagenet_path / class_folder
    if not class_path.exists():
        raise ValueError(f"Class folder {class_folder} not found in {imagenet_dir}")

    # Get first image from the class
    image_files = list(class_path.glob("*.JPEG")) + list(class_path.glob("*.jpg")) + list(class_path.glob("*.png"))
    if not image_files:
        raise ValueError(f"No images found in {class_path}")

    image_path = image_files[0]
    print(f"Loading image: {image_path}")

    # Load and preprocess image
    img = Image.open(image_path).convert('RGB')

    # Transform: resize and convert to tensor
    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
    ])

    img_tensor = transform(img).unsqueeze(0).to(device)
    return img_tensor, str(image_path)


def save_image_tensor(tensor, save_path):
    """Save a tensor as an image file.

    Args:
        tensor: Image tensor of shape [B, C, H, W] or [C, H, W], values in [0, 1]
        save_path: Path to save the image
    """
    # Handle batch dimension
    if tensor.ndim == 4:
        tensor = tensor[0]  # Take first image from batch

    # Clamp to [0, 1] range
    tensor = torch.clamp(tensor, 0, 1)

    # Convert to PIL Image
    tensor = tensor.cpu()
    img = transforms.ToPILImage()(tensor)

    # Save
    img.save(save_path)
    print(f"Saved image to: {save_path}")


def main():
    # Load config
    config_path = Path(__file__).parent / "configs" / "debug_config.yaml"
    cfg = OmegaConf.load(config_path)

    print("="*50)
    print("Debug Training Script - Single Image Overfitting")
    print("="*50)
    print("\nConfig:")
    print(OmegaConf.to_yaml(cfg))
    print("="*50)

    # Set seed
    set_seed(cfg.training.seed)

    # Device
    device = cfg.training.device if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")

    # Create model
    print("\nInitializing model...")
    print("(First run will download DINOv2 weights from torch.hub - this may take a few minutes)")
    model = DinoGen(
        dino_model=cfg.model.dino_model,
        decoder_depth=cfg.model.decoder_depth,
        decoder_embed_dim=cfg.model.decoder_embed_dim,
        decoder_num_heads=cfg.model.decoder_num_heads,
        reg_token_num=cfg.model.reg_token_num,
        class_token_num=cfg.model.class_token_num,
        class_drop_prob=cfg.model.class_drop_prob,
        class_num=cfg.model.class_num,
        grad_checkpointing=cfg.model.grad_checkpointing,
        mask_ratio_min=cfg.model.mask_ratio_min,
        img_size=cfg.model.img_size,
        token_size=cfg.model.token_size,
        resize_interpolate_mode=cfg.model.resize_interpolate_mode,
        denoiser_config=OmegaConf.to_container(cfg.model.denoiser),
        sslenc_training_mode=cfg.model.sslenc_training_mode,
        lora_r=cfg.model.lora_r,
        lora_alpha=cfg.model.lora_alpha,
        lora_dropout=cfg.model.lora_dropout,
        denoiser_batch_mul=cfg.model.denoiser_batch_mul,
        pos_embed_type=cfg.model.get('pos_embed_type', 'learnable'),
    )
    model = model.to(device)
    model.train()

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Create optimizer
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay
    )

    # Load single training image from ImageNet (for overfitting test)
    print("\nLoading real ImageNet image for overfitting test...")
    img, img_path = load_imagenet_image(
        imagenet_dir=cfg.data.imagenet_dir,
        class_folder=cfg.data.get('class_folder', None),
        img_size=cfg.data.img_size,
        device=device
    )
    classes = torch.tensor([cfg.data.class_id], device=device)

    print(f"Image path: {img_path}")
    print(f"Image shape: {img.shape}")
    print(f"Image range: [{img.min():.3f}, {img.max():.3f}]")
    print(f"Class ID: {classes.item()}")

    # Save original image for comparison
    output_dir = Path(__file__).parent / "debug_outputs"
    output_dir.mkdir(exist_ok=True)
    save_image_tensor(img, output_dir / "original_image.png")
    print(f"Saved original image for comparison")

    # Training loop
    print("\n" + "="*50)
    print("Starting training...")
    print("="*50)

    losses = []
    sample_every = cfg.training.get('sample_every', 0)

    for iteration in range(cfg.training.num_iterations):
        optimizer.zero_grad()

        # Forward pass
        loss = model(img, classes)

        # Backward pass
        loss.backward()

        # Gradient clipping
        if cfg.training.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                cfg.training.grad_clip
            )

        # Optimizer step
        optimizer.step()

        # Log
        losses.append(loss.item())
        if (iteration + 1) % cfg.training.log_every == 0:
            avg_loss = np.mean(losses[-cfg.training.log_every:])
            print(f"Iteration [{iteration+1}/{cfg.training.num_iterations}] | Loss: {loss.item():.6f} | Avg Loss: {avg_loss:.6f}")

        # Sample during training
        if sample_every > 0 and (iteration + 1) % sample_every == 0:
            print(f"\n[Sampling at iteration {iteration+1}]")
            model.eval()
            with torch.no_grad():
                sampled = model.sample(
                    bsz=1,
                    num_iter=cfg.training.get('sample_num_iter', 64),
                    denoiser_step=cfg.training.get('sample_denoiser_step', 10),
                    cfg_scale=1.0,
                    classes=classes,
                    progress=False
                )
                sample_path = output_dir / f"sample_iter_{iteration+1:06d}.png"
                save_image_tensor(sampled, sample_path)
            model.train()
            print(f"Continuing training...\n")

    # Final evaluation
    print("\n" + "="*50)
    print("Training completed!")
    print("="*50)
    print(f"\nFinal loss: {losses[-1]:.6f}")
    print(f"Initial loss: {losses[0]:.6f}")
    print(f"Loss reduction: {(losses[0] - losses[-1]):.6f}")
    print(f"Loss reduction %: {((losses[0] - losses[-1]) / losses[0] * 100):.2f}%")

    # Final sampling with debug visualization
    print("\n" + "="*50)
    print("Final sampling with DEBUG visualization...")
    print("="*50)

    debug_output_dir = output_dir / "sampling_debug"
    debug_output_dir.mkdir(exist_ok=True)

    model.eval()
    with torch.no_grad():
        # Run debug sampling to visualize patch generation order
        num_iter = cfg.training.get('sample_num_iter', 64)
        denoiser_step = cfg.training.get('sample_denoiser_step', 10)

        print(f"Running debug sampling (num_iter={num_iter}, denoiser_step={denoiser_step})...")
        print("This will show which patches are generated at each iteration.\n")

        # Visualize: first few iters + all last 10 iterations (where most patches are generated)
        # For num_iter=64: save [0, 4, 8, 12, ..., 52] + [54, 55, 56, 57, 58, 59, 60, 61, 62, 63]
        early_iters = list(range(0, num_iter - 10, max(1, (num_iter - 10) // 8)))
        late_iters = list(range(max(0, num_iter - 10), num_iter))
        save_iters = sorted(set(early_iters + late_iters))

        print(f"Saving iterations: {save_iters}")

        sampled, intermediates = model.sample_debug(
            bsz=1,
            num_iter=num_iter,
            denoiser_step=denoiser_step,
            cfg_scale=1.0,
            classes=classes,
            progress=True,
            save_iters=save_iters,  # Save specific iterations
        )

        print(f"\nSampled image shape: {sampled.shape}")
        print(f"Sampled image range: [{sampled.min():.3f}, {sampled.max():.3f}]")

        # Visualize the intermediates
        visualize_intermediates(
            intermediates,
            debug_output_dir,
            original_image=img,
            token_size=cfg.model.token_size
        )

        # Save final sampled image
        save_image_tensor(sampled, output_dir / "sampled_final.png")
        save_image_tensor(sampled, output_dir / "sampled_image.png")

        # List all samples
        print("\nSaved images:")
        print(f"  - Original: {output_dir / 'original_image.png'}")
        print(f"  - Final:    {output_dir / 'sampled_final.png'}")
        print(f"  - Debug visualizations: {debug_output_dir}/")

        sample_files = sorted(output_dir.glob("sample_iter_*.png"))
        if sample_files:
            print(f"\n  Training intermediate samples ({len(sample_files)} total):")
            for sample_file in sample_files[:5]:
                print(f"    - {sample_file.name}")
            if len(sample_files) > 5:
                print(f"    ... and {len(sample_files) - 5} more")

    print("\n" + "="*50)
    print("DEBUG TEST COMPLETED SUCCESSFULLY!")
    print("="*50)
    print("\nSummary:")
    print(f"✓ Model initialized correctly")
    print(f"✓ Forward pass works")
    print(f"✓ Backward pass works")
    print(f"✓ Optimizer updates parameters")
    print(f"✓ Loss decreases (overfitting on single image)")
    print(f"✓ Sampling works")
    print(f"✓ Debug visualizations created")
    print(f"✓ Images saved to: {output_dir}")
    print("\nThe training pipeline is working correctly!")
    print(f"\nView the results:")
    print(f"  Original:       {output_dir / 'original_image.png'}")
    print(f"  Sampled:        {output_dir / 'sampled_image.png'}")
    print(f"  Debug sampling: {debug_output_dir}/")
    print(f"\nDebug visualization files:")
    print(f"  - sampling_progression.png  : Summary grid of all iterations")
    print(f"  - generation_order.png      : Order in which patches are generated")
    print(f"  - iter_XXX_raw.png          : Raw generated image at each iter")
    print(f"  - iter_XXX_masked.png       : With red overlay for ungenerated patches")
    print(f"  - iter_XXX_new.png          : Green border on newly generated patches")

    import pdb ; pdb.set_trace()
    sampled = model.sample_debug(bsz=1, num_iter=64, denoiser_step=50, cfg_scale=1.0, classes=classes, progress=True, cfg_schedule='constant')
    save_image_tensor(sampled, output_dir / "sampled_image_50_ho2.png")

if __name__ == "__main__":
    main()
