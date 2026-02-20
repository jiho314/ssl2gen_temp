# Sampling During Training Guide

The training script now supports **sampling images during training** to visualize the learning progress.

## Configuration

In [configs/debug_config.yaml](configs/debug_config.yaml):

```yaml
training:
  num_iterations: 10000

  # Sampling during training
  sample_every: 1000        # Sample every N iterations (0 to disable)
  sample_num_iter: 64       # Number of AR iterations for sampling
  sample_denoiser_step: 10  # Denoiser steps for sampling
```

## What Happens During Training

When `sample_every > 0`, the script will:

1. Train normally
2. Every N iterations:
   - Pause training
   - Switch to eval mode
   - Generate a sample image
   - Save as `sample_iter_NNNNNN.png`
   - Resume training

## Output Files

After training completes, you'll have:

```
debug_outputs/
├── original_image.png           # Input ImageNet image
├── sample_iter_001000.png       # Sample at iteration 1000
├── sample_iter_002000.png       # Sample at iteration 2000
├── ...
├── sample_iter_010000.png       # Sample at iteration 10000
├── sampled_final.png            # Final sample after training
├── progression_grid.png         # Grid visualization (see below)
└── progression_comparison.png   # Strip visualization (see below)
```

## Visualization Scripts

### 1. Basic Comparison

```bash
python visualize_results.py
```

Creates side-by-side comparison of original and final sample.

### 2. Training Progression Grid

```bash
python visualize_progression.py
```

Creates two visualizations:

- **progression_grid.png**: Grid showing samples at different training iterations
  ```
  [Iter 1000] [Iter 2000] [Iter 3000] [Iter 4000]
  [Iter 5000] [Iter 6000] [Iter 7000] [Iter 8000]
  ```

- **progression_comparison.png**: Horizontal strip showing the progression
  ```
  [Original] [Training...] [Training...] [Final]
  ```

## Example Training Output

```
Iteration [1000/10000] | Loss: 0.234567 | Avg Loss: 0.245678

[Sampling at iteration 1000]
Saved image to: debug_outputs/sample_iter_001000.png
Continuing training...

Iteration [1010/10000] | Loss: 0.233456 | Avg Loss: 0.244567
...
```

## Performance Considerations

- Sampling takes time (~10-30 seconds depending on settings)
- Set `sample_every` appropriately:
  - Too frequent: Training will be very slow
  - Too infrequent: Won't see intermediate progress
  - Recommended: Every 1000-2000 iterations for 10K training

- Reduce sampling time by:
  - Lowering `sample_num_iter` (default: 64)
  - Lowering `sample_denoiser_step` (default: 10)

## Disabling Sampling

Set `sample_every: 0` in config to disable intermediate sampling:

```yaml
training:
  sample_every: 0  # No intermediate sampling
```

The final sample will still be generated at the end.

## Demo

Test the visualization without waiting for training:

```bash
# Create demo samples
python test_sampling_during_training.py

# Visualize progression
python visualize_progression.py
```

This creates fake samples to demonstrate what the progression looks like.
