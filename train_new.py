#!/usr/bin/env python3
"""
Flexible DDP training script for SSLGen model with multi-dataset support.

Usage:
    # Download datasets
    python train_new.py --download fashion_mnist --data_dir /dataset
    python train_new.py --download cifar10 --data_dir /dataset
    python train_new.py --download celeba --data_dir /dataset
    python train_new.py --download imagenet --data_dir /dataset  # requires manual setup

    # Single GPU training
    python train_new.py --config configs/train_config.yaml --exp_name my_experiment

    # Multi-GPU with torchrun
    torchrun --nproc_per_node=4 train_new.py --config configs/train_config.yaml --exp_name my_experiment

    # Resume
    torchrun --nproc_per_node=4 train_new.py --config configs/train_config.yaml --exp_name my_experiment --resume_last

Supported datasets:
    Small datasets:
    - mnist: MNIST (10 classes, 28x28 grayscale)
    - fashion_mnist: Fashion-MNIST (10 classes, 28x28 grayscale)
    - cifar10: CIFAR-10 (10 classes, 32x32)
    - cifar100: CIFAR-100 (100 classes, 32x32)
    - svhn: Street View House Numbers (10 classes, 32x32)

    Face datasets:
    - celeba: CelebA faces (10177 identities, 64x64)
    - lfw: Labeled Faces in the Wild (5749 identities, 64x64)

    Medium datasets:
    - stl10: STL-10 (10 classes, 96x96)
    - tiny_imagenet: Tiny ImageNet (200 classes, 64x64)

    Large datasets:
    - imagenet: ImageNet-1K (1000 classes, 224x224)
    - imagenet100: ImageNet-100 subset (100 classes, 224x224)
"""

import os
import sys
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Dataset
from torch.amp import autocast, GradScaler
from torchvision import datasets, transforms
from omegaconf import OmegaConf
from tqdm import tqdm

import wandb

from models.sslgen import DinoGen


# ============================================================================
# Dataset Registry
# ============================================================================

DATASET_INFO = {
    # Small datasets
    'mnist': {
        'class_num': 10,
        'default_img_size': 28,
        'mean': (0.1307,),
        'std': (0.3081,),
        'channels': 1,
    },
    'fashion_mnist': {
        'class_num': 10,
        'default_img_size': 28,
        'mean': (0.2860,),
        'std': (0.3530,),
        'channels': 1,
    },
    'cifar10': {
        'class_num': 10,
        'default_img_size': 32,
        'mean': (0.4914, 0.4822, 0.4465),
        'std': (0.2470, 0.2435, 0.2616),
        'channels': 3,
    },
    'cifar100': {
        'class_num': 100,
        'default_img_size': 32,
        'mean': (0.5071, 0.4867, 0.4408),
        'std': (0.2675, 0.2565, 0.2761),
        'channels': 3,
    },
    'svhn': {
        'class_num': 10,
        'default_img_size': 32,
        'mean': (0.4377, 0.4438, 0.4728),
        'std': (0.1980, 0.2010, 0.1970),
        'channels': 3,
    },
    # Face datasets
    'celeba': {
        'class_num': 10177,  # identities (can also use 40 binary attributes)
        'default_img_size': 64,
        'mean': (0.5063, 0.4258, 0.3832),
        'std': (0.3107, 0.2904, 0.2897),
        'channels': 3,
    },
    'lfw': {
        'class_num': 5749,  # number of identities
        'default_img_size': 64,
        'mean': (0.485, 0.456, 0.406),
        'std': (0.229, 0.224, 0.225),
        'channels': 3,
    },
    # Medium datasets
    'stl10': {
        'class_num': 10,
        'default_img_size': 96,
        'mean': (0.4467, 0.4398, 0.4066),
        'std': (0.2603, 0.2566, 0.2713),
        'channels': 3,
    },
    'tiny_imagenet': {
        'class_num': 200,
        'default_img_size': 64,
        'mean': (0.4802, 0.4481, 0.3975),
        'std': (0.2770, 0.2691, 0.2821),
        'channels': 3,
    },
    # Large datasets
    'imagenet': {
        'class_num': 1000,
        'default_img_size': 224,
        'mean': (0.485, 0.456, 0.406),
        'std': (0.229, 0.224, 0.225),
        'channels': 3,
    },
    'imagenet100': {
        'class_num': 100,
        'default_img_size': 224,
        'mean': (0.485, 0.456, 0.406),
        'std': (0.229, 0.224, 0.225),
        'channels': 3,
    },
}


def get_dataset_info(dataset_name: str) -> dict:
    """Get dataset info by name."""
    dataset_name = dataset_name.lower()
    if dataset_name not in DATASET_INFO:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(DATASET_INFO.keys())}")
    return DATASET_INFO[dataset_name]


# ============================================================================
# Dataset Download
# ============================================================================

def download_dataset(dataset_name: str, data_dir: str):
    """Download dataset to specified directory."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    dataset_name = dataset_name.lower()

    if dataset_name == 'mnist':
        print(f"Downloading MNIST to {data_dir}/mnist...")
        datasets.MNIST(root=data_dir / 'mnist', train=True, download=True)
        datasets.MNIST(root=data_dir / 'mnist', train=False, download=True)
        print("MNIST download complete!")

    elif dataset_name == 'fashion_mnist':
        print(f"Downloading Fashion-MNIST to {data_dir}/fashion_mnist...")
        datasets.FashionMNIST(root=data_dir / 'fashion_mnist', train=True, download=True)
        datasets.FashionMNIST(root=data_dir / 'fashion_mnist', train=False, download=True)
        print("Fashion-MNIST download complete!")

    elif dataset_name == 'cifar10':
        print(f"Downloading CIFAR-10 to {data_dir}/cifar10...")
        datasets.CIFAR10(root=data_dir / 'cifar10', train=True, download=True)
        datasets.CIFAR10(root=data_dir / 'cifar10', train=False, download=True)
        print("CIFAR-10 download complete!")

    elif dataset_name == 'cifar100':
        print(f"Downloading CIFAR-100 to {data_dir}/cifar100...")
        datasets.CIFAR100(root=data_dir / 'cifar100', train=True, download=True)
        datasets.CIFAR100(root=data_dir / 'cifar100', train=False, download=True)
        print("CIFAR-100 download complete!")

    elif dataset_name == 'svhn':
        print(f"Downloading SVHN to {data_dir}/svhn...")
        datasets.SVHN(root=data_dir / 'svhn', split='train', download=True)
        datasets.SVHN(root=data_dir / 'svhn', split='test', download=True)
        print("SVHN download complete!")

    elif dataset_name == 'stl10':
        print(f"Downloading STL-10 to {data_dir}/stl10...")
        datasets.STL10(root=data_dir / 'stl10', split='train', download=True)
        datasets.STL10(root=data_dir / 'stl10', split='test', download=True)
        # Also download unlabeled for potential use
        datasets.STL10(root=data_dir / 'stl10', split='unlabeled', download=True)
        print("STL-10 download complete!")

    elif dataset_name == 'celeba':
        print(f"Downloading CelebA to {data_dir}/celeba...")
        print("Note: CelebA is large (~1.4GB). This may take a while...")
        try:
            datasets.CelebA(root=data_dir / 'celeba', split='train', download=True)
            datasets.CelebA(root=data_dir / 'celeba', split='valid', download=True)
            datasets.CelebA(root=data_dir / 'celeba', split='test', download=True)
            print("CelebA download complete!")
        except Exception as e:
            print(f"CelebA download failed: {e}")
            print("Please download manually from: https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html")
            print(f"Extract to: {data_dir}/celeba/")

    elif dataset_name == 'lfw':
        print(f"Downloading LFW to {data_dir}/lfw...")
        datasets.LFWPeople(root=data_dir / 'lfw', split='train', download=True)
        datasets.LFWPeople(root=data_dir / 'lfw', split='test', download=True)
        print("LFW download complete!")

    elif dataset_name == 'imagenet':
        print("ImageNet requires manual download due to license restrictions.")
        print("Please follow these steps:")
        print("  1. Register at https://image-net.org/")
        print("  2. Download ILSVRC2012_img_train.tar and ILSVRC2012_img_val.tar")
        print(f"  3. Extract to {data_dir}/imagenet/train and {data_dir}/imagenet/val")
        print("  4. Run: python -c \"from torchvision.datasets import ImageNet; ImageNet('{data_dir}/imagenet', split='train')\"")

    elif dataset_name == 'tiny_imagenet':
        import urllib.request
        import zipfile

        url = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
        zip_path = data_dir / "tiny-imagenet-200.zip"
        extract_dir = data_dir / "tiny_imagenet"

        print(f"Downloading Tiny ImageNet to {extract_dir}...")

        if not zip_path.exists():
            print(f"Downloading from {url}...")
            urllib.request.urlretrieve(url, zip_path)

        print("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)

        # Rename to standard name
        if (data_dir / "tiny-imagenet-200").exists():
            (data_dir / "tiny-imagenet-200").rename(extract_dir)
        zip_path.unlink()

        print("Tiny ImageNet download complete!")
        print("Note: You may need to reorganize val folder for ImageFolder compatibility.")

    elif dataset_name == 'imagenet100':
        print("ImageNet-100 is a subset of ImageNet.")
        print("Please first download ImageNet, then create a subset with 100 classes.")
        print("Example class list: https://github.com/HobbitLong/CMC/blob/master/imagenet100.txt")

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(DATASET_INFO.keys())}")


# ============================================================================
# Dataset Factory
# ============================================================================

def get_transforms(dataset_name: str, img_size: int, is_train: bool = True) -> transforms.Compose:
    """Get transforms for a specific dataset."""
    info = get_dataset_info(dataset_name)
    mean, std = info['mean'], info['std']
    default_size = info['default_img_size']
    channels = info.get('channels', 3)

    transform_list = []

    # Grayscale to RGB conversion for 1-channel datasets
    if channels == 1:
        transform_list.append(transforms.Grayscale(num_output_channels=3))
        # Replicate mean/std for 3 channels
        mean = mean * 3 if len(mean) == 1 else mean
        std = std * 3 if len(std) == 1 else std

    if is_train:
        if dataset_name in ('mnist', 'fashion_mnist'):
            # MNIST-like: small grayscale, resize then augment
            transform_list.extend([
                transforms.Resize(img_size),
                transforms.RandomCrop(img_size, padding=img_size // 8),
                transforms.RandomHorizontalFlip() if dataset_name != 'mnist' else transforms.Lambda(lambda x: x),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])
        elif dataset_name in ('cifar10', 'cifar100', 'svhn'):
            # CIFAR/SVHN: small color images
            transform_list.extend([
                transforms.Resize(img_size) if img_size != default_size else transforms.Lambda(lambda x: x),
                transforms.RandomCrop(img_size, padding=img_size // 8),
                transforms.RandomHorizontalFlip() if dataset_name != 'svhn' else transforms.Lambda(lambda x: x),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])
        elif dataset_name == 'stl10':
            # STL-10: medium size
            transform_list.extend([
                transforms.Resize(img_size) if img_size != default_size else transforms.Lambda(lambda x: x),
                transforms.RandomCrop(img_size, padding=img_size // 8),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])
        elif dataset_name in ('celeba', 'lfw'):
            # Face datasets: center crop to remove background, then resize
            transform_list.extend([
                transforms.CenterCrop(148) if dataset_name == 'celeba' else transforms.CenterCrop(200),
                transforms.Resize(img_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])
        elif dataset_name == 'tiny_imagenet':
            transform_list.extend([
                transforms.Resize(img_size) if img_size != default_size else transforms.Lambda(lambda x: x),
                transforms.RandomCrop(img_size, padding=img_size // 8),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])
        else:  # imagenet, imagenet100
            transform_list.extend([
                transforms.Resize(int(img_size * 1.14)),  # 256 for 224
                transforms.RandomCrop(img_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])
    else:
        # Validation transforms
        if dataset_name in ('mnist', 'fashion_mnist'):
            transform_list.extend([
                transforms.Resize(img_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])
        elif dataset_name in ('cifar10', 'cifar100', 'svhn', 'stl10', 'tiny_imagenet'):
            transform_list.extend([
                transforms.Resize(img_size) if img_size != default_size else transforms.Lambda(lambda x: x),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])
        elif dataset_name in ('celeba', 'lfw'):
            transform_list.extend([
                transforms.CenterCrop(148) if dataset_name == 'celeba' else transforms.CenterCrop(200),
                transforms.Resize(img_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])
        else:  # imagenet, imagenet100
            transform_list.extend([
                transforms.Resize(int(img_size * 1.14)),
                transforms.CenterCrop(img_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])

    return transforms.Compose(transform_list)


def build_dataset(cfg, is_train: bool = True) -> Dataset:
    """Build dataset from config."""
    dataset_name = cfg.data.dataset.lower()
    data_dir = Path(cfg.data.data_dir)
    img_size = cfg.model.img_size

    transform = get_transforms(dataset_name, img_size, is_train)

    if dataset_name == 'mnist':
        dataset_path = data_dir / 'mnist'
        if not dataset_path.exists():
            dataset_path = data_dir
        dataset = datasets.MNIST(
            root=dataset_path,
            train=is_train,
            transform=transform,
            download=False,
        )

    elif dataset_name == 'fashion_mnist':
        dataset_path = data_dir / 'fashion_mnist'
        if not dataset_path.exists():
            dataset_path = data_dir
        dataset = datasets.FashionMNIST(
            root=dataset_path,
            train=is_train,
            transform=transform,
            download=False,
        )

    elif dataset_name == 'cifar10':
        dataset_path = data_dir / 'cifar10'
        # Support both standard and pre-extracted paths
        if not dataset_path.exists():
            dataset_path = data_dir  # Try parent dir
        dataset = datasets.CIFAR10(
            root=dataset_path,
            train=is_train,
            transform=transform,
            download=False,
        )

    elif dataset_name == 'cifar100':
        dataset_path = data_dir / 'cifar100'
        if not dataset_path.exists():
            dataset_path = data_dir
        dataset = datasets.CIFAR100(
            root=dataset_path,
            train=is_train,
            transform=transform,
            download=False,
        )

    elif dataset_name == 'svhn':
        dataset_path = data_dir / 'svhn'
        if not dataset_path.exists():
            dataset_path = data_dir
        split = 'train' if is_train else 'test'
        dataset = datasets.SVHN(
            root=dataset_path,
            split=split,
            transform=transform,
            download=False,
        )

    elif dataset_name == 'stl10':
        dataset_path = data_dir / 'stl10'
        if not dataset_path.exists():
            dataset_path = data_dir
        split = 'train' if is_train else 'test'
        dataset = datasets.STL10(
            root=dataset_path,
            split=split,
            transform=transform,
            download=False,
        )

    elif dataset_name == 'celeba':
        dataset_path = data_dir / 'celeba'
        if not dataset_path.exists():
            dataset_path = data_dir
        split = 'train' if is_train else 'valid'
        # Use identity as target (for class-conditional generation)
        dataset = datasets.CelebA(
            root=dataset_path,
            split=split,
            target_type='identity',
            transform=transform,
            download=False,
        )

    elif dataset_name == 'lfw':
        dataset_path = data_dir / 'lfw'
        if not dataset_path.exists():
            dataset_path = data_dir
        split = 'train' if is_train else 'test'
        dataset = datasets.LFWPeople(
            root=dataset_path,
            split=split,
            transform=transform,
            download=False,
        )

    elif dataset_name in ('imagenet', 'imagenet100'):
        split = 'train' if is_train else 'val'
        dataset_path = data_dir / 'imagenet' / split
        if not dataset_path.exists():
            dataset_path = data_dir / split  # fallback
        dataset = datasets.ImageFolder(
            root=str(dataset_path),
            transform=transform,
        )

    elif dataset_name == 'tiny_imagenet':
        split = 'train' if is_train else 'val'
        dataset_path = data_dir / 'tiny_imagenet' / split
        if not dataset_path.exists():
            dataset_path = data_dir / 'tiny-imagenet-200' / split
        dataset = datasets.ImageFolder(
            root=str(dataset_path),
            transform=transform,
        )

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    return dataset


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
    parser = argparse.ArgumentParser(description="Train SSLGen model with multi-dataset support (DDP)")

    # Download mode
    parser.add_argument("--download", type=str, default=None,
                        choices=['mnist', 'fashion_mnist', 'cifar10', 'cifar100', 'svhn',
                                 'stl10', 'celeba', 'lfw', 'tiny_imagenet', 'imagenet', 'imagenet100'],
                        help="Download specified dataset and exit")
    parser.add_argument("--data_dir", type=str, default="/dataset",
                        help="Data directory for download/training")

    # Config
    parser.add_argument("--config", type=str, default=None, help="Path to config file (optional if resuming)")
    parser.add_argument("--exp_name", type=str, default=None, help="Experiment name")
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
    """Create dataloader with DistributedSampler."""
    dataset = build_dataset(cfg, is_train=True)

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
    """Generate and save sample images as grids (only from rank 0)."""
    if not is_main_process():
        return None

    model_for_sample = get_model_for_saving(model)
    model_for_sample.eval()

    from torchvision.utils import make_grid, save_image
    from PIL import Image

    # Get dataset info for denormalization
    dataset_name = cfg.data.dataset.lower()
    info = get_dataset_info(dataset_name)

    num_samples = cfg.training.get('sample_batch_size', 16)
    nrow = int(num_samples ** 0.5)

    mean = torch.tensor(info['mean'], device=device).view(1, 3, 1, 1)
    std = torch.tensor(info['std'], device=device).view(1, 3, 1, 1)

    def denormalize(x):
        return (x * std + mean).clamp(0, 1)

    def tensor_to_pil(grid_tensor):
        grid_np = grid_tensor.permute(1, 2, 0).cpu().numpy()
        grid_np = (grid_np * 255).astype('uint8')
        return Image.fromarray(grid_np)

    with torch.no_grad():
        class_num = cfg.model.class_num
        classes = torch.randint(0, class_num, (num_samples,), device=device)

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

        if save_local:
            grid_path_cfg = sample_dir / f"step_{step:08d}_cfg{cfg_scale}.png"
            grid_path_nocfg = sample_dir / f"step_{step:08d}_nocfg.png"
            save_image(grid_cfg, grid_path_cfg)
            save_image(grid_nocfg, grid_path_nocfg)

    model_for_sample.train()
    return {'cfg': tensor_to_pil(grid_cfg), 'nocfg': tensor_to_pil(grid_nocfg)}


def reduce_loss(loss, world_size):
    """Reduce loss across all processes."""
    if world_size == 1:
        return loss.item()

    reduced_loss = loss.clone()
    dist.all_reduce(reduced_loss, op=dist.ReduceOp.SUM)
    return (reduced_loss / world_size).item()


# ============================================================================
# Config validation
# ============================================================================

def validate_and_update_config(cfg):
    """Validate config and auto-set class_num from dataset if needed."""
    dataset_name = cfg.data.dataset.lower()
    info = get_dataset_info(dataset_name)

    # Auto-set class_num if not specified or mismatched
    if 'class_num' not in cfg.model or cfg.model.class_num != info['class_num']:
        print_rank0(f"Setting class_num to {info['class_num']} for {dataset_name}")
        cfg.model.class_num = info['class_num']

    # Warn if img_size differs from default
    if cfg.model.img_size != info['default_img_size']:
        print_rank0(f"Note: Using img_size={cfg.model.img_size} (default for {dataset_name} is {info['default_img_size']})")

    return cfg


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
        cfg = OmegaConf.load(args.config)
        print_rank0(f"Loaded config from {args.config}")

        if exp_config_path.exists():
            exp_cfg = OmegaConf.load(exp_config_path)
            if cfg != exp_cfg:
                raise ValueError(
                    f"Config mismatch! Provided config ({args.config}) differs from "
                    f"existing experiment config ({exp_config_path}). "
                    f"Remove --config to use the saved config, or delete the experiment directory to start fresh."
                )
    elif (args.resume_last or args.resume_from) and exp_config_path.exists():
        cfg = OmegaConf.load(exp_config_path)
        print_rank0(f"Loaded config from {exp_config_path}")
    else:
        raise ValueError(
            f"--config is required when not resuming. "
            f"Or ensure {exp_config_path} exists when resuming."
        )

    # Override data_dir from args if provided
    if args.data_dir:
        cfg.data.data_dir = args.data_dir

    # Override config with args
    if args.batch_size:
        cfg.training.batch_size = args.batch_size
    if args.learning_rate:
        cfg.training.learning_rate = args.learning_rate
    if args.num_steps:
        cfg.training.num_steps = args.num_steps

    # Validate and update config
    cfg = validate_and_update_config(cfg)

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
    print_rank0(f"\nBuilding model for {cfg.data.dataset}...")
    print_rank0(f"  - class_num: {cfg.model.class_num}")
    print_rank0(f"  - img_size: {cfg.model.img_size}")
    model = build_model(cfg, device)

    # Count parameters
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

    # Optimizer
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
    min_lr = cfg.training.get('learning_rate_min', 0.0)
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
    scaler = GradScaler('cuda', enabled=(precision == 'fp16'))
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

    barrier()

    # Dataloader
    print_rank0(f"\nLoading {cfg.data.dataset} dataset...")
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

        if sampler is not None:
            sampler.set_epoch(epoch)

        for images, labels in dataloader:
            if step >= num_steps:
                break

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            with autocast(device_type='cuda', dtype=amp_dtype, enabled=use_amp):
                loss = model(images, labels)

            scaler.scale(loss).backward()

            grad_clip = cfg.training.get('grad_clip', 1.0)
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            step += 1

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

            if step % args.last_ckpt_every == 0:
                barrier()
                if is_main_process():
                    last_ckpt_path = ckpt_dir / "last.ckpt"
                    save_checkpoint(model, optimizer, scheduler, scaler, step, epoch, last_ckpt_path)
                    tqdm.write(f"Saved last.ckpt at step {step}")
                barrier()

            if step % args.ckpt_every == 0:
                barrier()
                if is_main_process():
                    ckpt_path = ckpt_dir / f"step_{step:08d}.pt"
                    save_checkpoint(model, optimizer, scheduler, scaler, step, epoch, ckpt_path)
                    tqdm.write(f"Saved checkpoint at step {step}")
                barrier()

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

        print("Generating final samples...")
        save_samples(model, step, sample_dir, cfg, device, save_local=True)

        if not args.no_wandb:
            wandb.finish()

    cleanup_distributed()


# ============================================================================
# Entry point
# ============================================================================

if __name__ == "__main__":
    args = parse_args()

    # Handle download mode
    if args.download:
        download_dataset(args.download, args.data_dir)
        sys.exit(0)

    # Training mode requires exp_name
    if not args.exp_name:
        print("Error: --exp_name is required for training")
        sys.exit(1)

    train(args)
