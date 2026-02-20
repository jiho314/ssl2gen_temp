#!/usr/bin/env python3
"""
Flexible DDP training script for SSLGen model.

Usage:
    # Single GPU
    python train.py --config configs/train_config.yaml --exp_name my_experiment

    # Multi-GPU with torchrun
    torchrun --nproc_per_node=4 train.py --config configs/train_config.yaml --exp_name my_experiment

    # Multi-node
    torchrun --nnodes=2 --nproc_per_node=4 --node_rank=0 --master_addr=<MASTER_IP> --master_port=29500 \
        train.py --config configs/train_config.yaml --exp_name my_experiment

    # Resume
    torchrun --nproc_per_node=4 train.py --config configs/train_config.yaml --exp_name my_experiment --resume_last
"""

import os
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.amp import autocast, GradScaler
from torchvision import datasets, transforms
from omegaconf import OmegaConf
from tqdm import tqdm

import wandb

from models.sslgen import DinoGen


# ============================================================================
# Distributed utilities
# ============================================================================

def setup_distributed():
    """Initialize distributed training from torchrun environment."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])

        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            world_size=world_size,
            rank=rank,
        )
        torch.cuda.set_device(local_rank)

        return rank, world_size, local_rank
    else:
        # Single GPU fallback
        return 0, 1, 0


def cleanup_distributed():
    """Cleanup distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process():
    """Check if current process is the main process (rank 0)."""
    if dist.is_initialized():
        return dist.get_rank() == 0
    return True


def get_rank():
    """Get current process rank."""
    if dist.is_initialized():
        return dist.get_rank()
    return 0


def get_world_size():
    """Get world size."""
    if dist.is_initialized():
        return dist.get_world_size()
    return 1


def barrier():
    """Synchronize all processes."""
    if dist.is_initialized():
        dist.barrier()


def print_rank0(*args, **kwargs):
    """Print only from rank 0."""
    if is_main_process():
        print(*args, **kwargs)


# ============================================================================
# Argument parsing
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Train SSLGen model (DDP)")

    # Config
    parser.add_argument("--config", type=str, default=None, help="Path to config file (optional if resuming)")
    parser.add_argument("--exp_name", type=str, required=True, help="Experiment name")
    parser.add_argument("--exps_dir", type=str, default="./exps", help="Experiments directory")

    # Training control
    parser.add_argument("--resume_last", action="store_true", help="Resume from last.ckpt")
    parser.add_argument("--resume_from", type=str, default=None, help="Resume from specific checkpoint")

    # Override config values
    parser.add_argument("--batch_size", type=int, default=None, help="Global batch size (overrides config)")
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--num_steps", type=int, default=None)

    # Checkpointing
    parser.add_argument("--ckpt_every", type=int, default=10000, help="Save checkpoint every N steps")
    parser.add_argument("--last_ckpt_every", type=int, default=1000, help="Save last.ckpt every N steps")
    parser.add_argument("--sample_every", type=int, default=5000, help="Sample every N steps")

    # Logging
    parser.add_argument("--log_every", type=int, default=100, help="Log every N steps")
    parser.add_argument("--wandb_project", type=str, default="sslgen", help="WandB project name")
    parser.add_argument("--wandb_entity", type=str, default=None, help="WandB entity (username or team)")
    parser.add_argument("--wandb_key", type=str, default=None, help="WandB API key")
    parser.add_argument("--no_wandb", action="store_true", help="Disable wandb logging")
    parser.add_argument("--sample_at_first", action="store_true", help="Generate samples at step 0")

    # Hardware
    parser.add_argument("--num_workers", type=int, default=8, help="DataLoader workers per GPU")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    return parser.parse_args()


# ============================================================================
# Training utilities
# ============================================================================

def set_seed(seed, rank=0):
    """Set random seed with rank offset for different random states per GPU."""
    seed = seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_experiment(args, cfg):
    """Setup experiment directory structure (only on rank 0)."""
    exp_dir = Path(args.exps_dir) / args.exp_name
    ckpt_dir = exp_dir / "checkpoints"
    sample_dir = exp_dir / "samples"

    if is_main_process():
        exp_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        sample_dir.mkdir(parents=True, exist_ok=True)

        # Save config
        config_path = exp_dir / "config.yaml"
        if not args.resume_last and not args.resume_from:
            OmegaConf.save(cfg, config_path)
            print(f"Config saved to {config_path}")

    barrier()  # Wait for rank 0 to create directories

    return exp_dir, ckpt_dir, sample_dir


def get_dataloader(cfg, args, rank, world_size):
    """Create ImageNet dataloader with DistributedSampler."""
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(cfg.model.img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = datasets.ImageFolder(
        root=cfg.data.imagenet_dir,
        transform=transform
    )

    # Calculate per-GPU batch size from global_batch_size
    global_batch_size = args.batch_size if args.batch_size else cfg.training.global_batch_size
    batch_size = global_batch_size // world_size
    assert global_batch_size % world_size == 0, \
        f"global_batch_size ({global_batch_size}) must be divisible by world_size ({world_size})"

    # Use DistributedSampler for multi-GPU
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=True,
    ) if world_size > 1 else None

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    return dataloader, sampler


def build_model(cfg, device):
    """Build and return the model."""
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    # # Convert nested denoiser_config if needed
    # if 'denoiser_config' in model_cfg and isinstance(model_cfg['denoiser_config'], dict):
    #     pass  # already converted
    model = DinoGen(**model_cfg)
    model = model.to(device)
    return model


def get_model_for_saving(model):
    """Get the underlying model (handles DDP wrapper)."""
    if isinstance(model, DDP):
        return model.module
    return model


def save_checkpoint(model, optimizer, scheduler, scaler, step, epoch, ckpt_path):
    """Save training checkpoint (only from rank 0)."""
    if not is_main_process():
        return

    model_to_save = get_model_for_saving(model)
    checkpoint = {
        'step': step,
        'epoch': epoch,
        'model_state_dict': model_to_save.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'scaler_state_dict': scaler.state_dict() if scaler else None,
    }
    torch.save(checkpoint, ckpt_path)


def load_checkpoint(model, optimizer, scheduler, scaler, ckpt_path, device):
    """Load training checkpoint."""
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    model_to_load = get_model_for_saving(model)
    model_to_load.load_state_dict(checkpoint['model_state_dict'])

    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler and checkpoint.get('scheduler_state_dict'):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    if scaler and checkpoint.get('scaler_state_dict'):
        scaler.load_state_dict(checkpoint['scaler_state_dict'])

    return checkpoint['step'], checkpoint['epoch']


def save_samples(model, step, sample_dir, cfg, device, save_local=False):
    """Generate and save sample images as grids (only from rank 0).

    Args:
        save_local: If True, save images to local disk. Default is False.

    Returns:
        Dictionary with 'cfg' and 'nocfg' grid images as PIL Images for wandb logging.
    """
    if not is_main_process():
        return None

    model_for_sample = get_model_for_saving(model)
    model_for_sample.eval()

    from torchvision.utils import make_grid, save_image
    from PIL import Image

    # Use sample_batch_size from config
    num_samples = cfg.training.get('sample_batch_size', 16)
    nrow = int(num_samples ** 0.5)  # Square grid

    # Denormalize helper
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def denormalize(x):
        return (x * std + mean).clamp(0, 1)

    def tensor_to_pil(grid_tensor):
        """Convert grid tensor to PIL Image for wandb logging."""
        grid_np = grid_tensor.permute(1, 2, 0).cpu().numpy()
        grid_np = (grid_np * 255).astype('uint8')
        return Image.fromarray(grid_np)

    with torch.no_grad():
        # Sample random classes
        classes = torch.randint(0, cfg.model.class_num, (num_samples,), device=device)

        # Sample with CFG (cfg_scale from config)
        cfg_scale = cfg.training.get('sample_cfg_scale', 1.5)
        samples_cfg = model_for_sample.sample(
            bsz=num_samples,
            num_iter=cfg.training.get('sample_num_iter', 64),
            denoiser_step=cfg.training.get('sample_denoiser_step', 50),
            cfg_scale=cfg_scale,
            cfg_schedule=cfg.training.get('sample_cfg_schedule', 'linear'),
            classes=classes,
            temperature=cfg.training.get('sample_temperature', 1.0),
            progress=False,
        )
        samples_cfg = denormalize(samples_cfg)
        grid_cfg = make_grid(samples_cfg, nrow=nrow)

        # Sample without CFG (cfg_scale=1.0)
        samples_nocfg = model_for_sample.sample(
            bsz=num_samples,
            num_iter=cfg.training.get('sample_num_iter', 64),
            denoiser_step=cfg.training.get('sample_denoiser_step', 50),
            cfg_scale=1.0,
            cfg_schedule='constant',
            classes=classes,
            temperature=cfg.training.get('sample_temperature', 1.0),
            progress=False,
        )
        samples_nocfg = denormalize(samples_nocfg)
        grid_nocfg = make_grid(samples_nocfg, nrow=nrow)

        # Save grids locally if requested
        if save_local:
            grid_path_cfg = sample_dir / f"step_{step:08d}_cfg{cfg_scale}.png"
            grid_path_nocfg = sample_dir / f"step_{step:08d}_nocfg.png"
            save_image(grid_cfg, grid_path_cfg)
            save_image(grid_nocfg, grid_path_nocfg)

    model_for_sample.train()
    # Return PIL images for wandb logging
    return {'cfg': tensor_to_pil(grid_cfg), 'nocfg': tensor_to_pil(grid_nocfg)}


def reduce_loss(loss, world_size):
    """Reduce loss across all processes."""
    if world_size == 1:
        return loss.item()

    reduced_loss = loss.clone()
    dist.all_reduce(reduced_loss, op=dist.ReduceOp.SUM)
    return (reduced_loss / world_size).item()


# ============================================================================
# Main training function
# ============================================================================

def train(args):
    # Setup distributed
    rank, world_size, local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    print_rank0(f"Distributed training: {world_size} GPU(s)")
    if world_size > 1:
        print(f"[Rank {rank}] Using device: {device}")

    # Load config
    exp_dir = Path(args.exps_dir) / args.exp_name
    exp_config_path = exp_dir / "config.yaml"

    if args.config:
        # Use provided config
        cfg = OmegaConf.load(args.config)
        print_rank0(f"Loaded config from {args.config}")

        # Check if exp config exists and matches (when resuming)
        if exp_config_path.exists():
            exp_cfg = OmegaConf.load(exp_config_path)
            if cfg != exp_cfg:
                raise ValueError(
                    f"Config mismatch! Provided config ({args.config}) differs from "
                    f"existing experiment config ({exp_config_path}). "
                    f"Remove --config to use the saved config, or delete the experiment directory to start fresh."
                )
    elif (args.resume_last or args.resume_from) and exp_config_path.exists():
        # Resume: load config from experiment directory
        cfg = OmegaConf.load(exp_config_path)
        print_rank0(f"Loaded config from {exp_config_path}")
    else:
        raise ValueError(
            f"--config is required when not resuming. "
            f"Or ensure {exp_config_path} exists when resuming."
        )

    # Override config with args
    if args.batch_size:
        cfg.training.batch_size = args.batch_size
    if args.learning_rate:
        cfg.training.learning_rate = args.learning_rate
    if args.num_steps:
        cfg.training.num_steps = args.num_steps

    # Setup
    set_seed(args.seed, rank)

    # Setup experiment directory
    exp_dir, ckpt_dir, sample_dir = setup_experiment(args, cfg)

    # Initialize wandb (only rank 0)
    if is_main_process() and not args.no_wandb:
        if args.wandb_key:
            wandb.login(key=args.wandb_key)
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.exp_name,
            config=OmegaConf.to_container(cfg),
            resume="allow" if args.resume_last or args.resume_from else None,
        )

    # Build model
    print_rank0("\nBuilding model...")
    model = build_model(cfg, device)

    # Count parameters (before DDP wrap)
    if is_main_process():
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")

    # Wrap with DDP
    if world_size > 1:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
            broadcast_buffers=False,
        )
        print_rank0("Model wrapped with DistributedDataParallel")

    # Optimizer (no LR scaling needed since global_batch_size is fixed)
    lr = args.learning_rate if args.learning_rate else cfg.training.learning_rate
    print_rank0(f"Learning rate: {lr}")

    model_params = get_model_for_saving(model).parameters()
    optimizer = torch.optim.AdamW(
        [p for p in model_params if p.requires_grad],
        lr=lr,
        weight_decay=cfg.training.get('weight_decay', 0.01),
        betas=tuple(cfg.training.get('betas', (0.9, 0.999))),
    )

    # Scheduler
    num_steps = args.num_steps if args.num_steps else cfg.training.get('num_steps', 100000)
    warmup_steps = cfg.training.get('warmup_steps', 1000)
    min_lr = cfg.training.get('learning_rate_min', 0.0)  # absolute minimum LR value
    min_lr_ratio = min_lr / lr if lr > 0 else 0.0

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, num_steps - warmup_steps)
        cosine_decay = 0.5 * (1 + np.cos(np.pi * progress))
        return min_lr_ratio + (1 - min_lr_ratio) * cosine_decay

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Mixed precision setup
    precision = cfg.training.get('precision', 'fp32')
    use_amp = precision in ('fp16', 'bf16')
    amp_dtype = torch.bfloat16 if precision == 'bf16' else torch.float16 if precision == 'fp16' else torch.float32
    scaler = GradScaler('cuda', enabled=(precision == 'fp16'))  # Only use scaler for fp16
    print_rank0(f"Precision: {precision} (autocast dtype: {amp_dtype})")

    # Resume from checkpoint
    start_step = 0
    start_epoch = 0

    if args.resume_last:
        last_ckpt_path = ckpt_dir / "last.ckpt"
        if last_ckpt_path.exists():
            print_rank0(f"Resuming from {last_ckpt_path}")
            start_step, start_epoch = load_checkpoint(model, optimizer, scheduler, scaler, last_ckpt_path, device)
            print_rank0(f"Resumed from step {start_step}, epoch {start_epoch}")
        else:
            print_rank0(f"Warning: last.ckpt not found at {last_ckpt_path}, starting from scratch")
    elif args.resume_from:
        print_rank0(f"Resuming from {args.resume_from}")
        start_step, start_epoch = load_checkpoint(model, optimizer, scheduler, scaler, args.resume_from, device)
        print_rank0(f"Resumed from step {start_step}, epoch {start_epoch}")

    barrier()  # Sync after loading checkpoint

    # Dataloader
    print_rank0("\nLoading dataset...")
    dataloader, sampler = get_dataloader(cfg, args, rank, world_size)

    if is_main_process():
        print(f"Dataset size: {len(dataloader.dataset):,} images")
        print(f"Global batch size: {dataloader.batch_size * world_size}")
        print(f"Per-GPU batch size: {dataloader.batch_size}")
        print(f"Steps per epoch: {len(dataloader):,}")

    # Training loop
    model.train()
    step = start_step
    epoch = start_epoch

    print_rank0(f"\nStarting training from step {step}...")
    print_rank0(f"Training for {num_steps} steps")

    pbar = tqdm(total=num_steps - start_step, initial=0, desc="Training", disable=not is_main_process())

    running_loss = 0.0
    log_steps = 0

    while step < num_steps:
        epoch += 1

        # Set epoch for DistributedSampler
        if sampler is not None:
            sampler.set_epoch(epoch)

        for batch_idx, (images, labels) in enumerate(dataloader):
            if step >= num_steps:
                break

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # Forward pass with autocast
            optimizer.zero_grad()
            with autocast(device_type='cuda', dtype=amp_dtype, enabled=use_amp):
                loss = model(images, labels)

            # Backward pass with scaler (for fp16)
            scaler.scale(loss).backward()

            # Gradient clipping
            grad_clip = cfg.training.get('grad_clip', 1.0)
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            step += 1

            # Reduce loss for logging
            reduced_loss = reduce_loss(loss, world_size)
            running_loss += reduced_loss
            log_steps += 1

            if is_main_process():
                pbar.update(1)
                pbar.set_postfix({
                    'loss': f'{reduced_loss:.4f}',
                    'lr': f'{scheduler.get_last_lr()[0]:.2e}',
                    'epoch': epoch,
                })

            # Logging (rank 0 only)
            if step % args.log_every == 0 and is_main_process():
                avg_loss = running_loss / log_steps

                log_dict = {
                    'train/loss': avg_loss,
                    'train/lr': scheduler.get_last_lr()[0],
                    'train/epoch': epoch,
                    'train/step': step,
                }

                if not args.no_wandb:
                    wandb.log(log_dict, step=step)

                running_loss = 0.0
                log_steps = 0

            # Save last checkpoint (rank 0 only)
            if step % args.last_ckpt_every == 0:
                barrier()  # Sync before saving
                if is_main_process():
                    last_ckpt_path = ckpt_dir / "last.ckpt"
                    save_checkpoint(model, optimizer, scheduler, scaler, step, epoch, last_ckpt_path)
                    tqdm.write(f"Saved last.ckpt at step {step}")
                barrier()  # Sync after saving

            # Save step checkpoint (rank 0 only)
            if step % args.ckpt_every == 0:
                barrier()
                if is_main_process():
                    ckpt_path = ckpt_dir / f"step_{step:08d}.pt"
                    save_checkpoint(model, optimizer, scheduler, scaler, step, epoch, ckpt_path)
                    tqdm.write(f"Saved checkpoint at step {step}")
                barrier()

            # Sample (rank 0 only)
            if (args.sample_every > 0 and step % args.sample_every == 0) or (step == 1 and args.sample_at_first):
                barrier()
                if is_main_process():
                    tqdm.write(f"Generating samples at step {step}...")
                    samples = save_samples(model, step, sample_dir, cfg, device)

                    if not args.no_wandb and samples is not None:
                        wandb.log({
                            'samples/cfg': wandb.Image(samples['cfg']),
                            'samples/nocfg': wandb.Image(samples['nocfg']),
                        }, step=step)

                    tqdm.write(f"Samples saved to {sample_dir}")
                barrier()

    pbar.close()

    # Save final checkpoint
    barrier()
    if is_main_process():
        final_ckpt_path = ckpt_dir / f"final_step_{step:08d}.pt"
        save_checkpoint(model, optimizer, scheduler, scaler, step, epoch, final_ckpt_path)
        print(f"\nTraining complete! Final checkpoint saved to {final_ckpt_path}")

        # Final samples
        print("Generating final samples...")
        save_samples(model, step, sample_dir, cfg, device, save_local=True)

        if not args.no_wandb:
            wandb.finish()

    # Cleanup
    cleanup_distributed()


if __name__ == "__main__":
    args = parse_args()
    train(args)
