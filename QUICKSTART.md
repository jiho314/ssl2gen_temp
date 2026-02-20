# SSLGen Debug Training - Quick Start

## What I Created

I've set up a minimal training script for logical debugging that trains on a **single image** to verify everything works.

### Files Created

1. **[configs/debug_config.yaml](configs/debug_config.yaml)** - Complete configuration using OmegaConf
2. **[train_debug.py](train_debug.py)** - Training script for single-image overfitting test
3. **[DEBUG_TRAINING.md](DEBUG_TRAINING.md)** - Detailed documentation

## Quick Run

```bash
cd /home/ljeadec31/opt/ssl2gen-top/ssl2gen
python train_debug.py
```

## What It Does

1. ✓ Loads config from YAML using OmegaConf
2. ✓ Initializes DinoGen model with DINOv2 encoder
3. ✓ Loads a real ImageNet image from `/dataset/imagenet/train`
4. ✓ Trains for 100 iterations (overfits on single image)
5. ✓ Logs loss every 10 iterations
6. ✓ Tests sampling at the end
7. ✓ Saves original and sampled images to `debug_outputs/`

## Expected Behavior

**Loss should decrease** over iterations, showing the model can learn (overfit) on the single image.

Example output:
```
Iteration [10/100] | Loss: 0.234567 | Avg Loss: 0.245678
Iteration [20/100] | Loss: 0.123456 | Avg Loss: 0.156789
...
Iteration [100/100] | Loss: 0.012345 | Avg Loss: 0.023456
```

## Configuration via YAML

All settings are in [configs/debug_config.yaml](configs/debug_config.yaml):

```yaml
model:
  type: "dino"
  dino_model: "dinov2_vits14"  # Small model for fast debugging
  sslenc_training_mode: "freeze"  # Freeze encoder, train decoder only

training:
  batch_size: 1
  num_iterations: 10000
  learning_rate: 1e-4
  sample_every: 1000  # Sample every N iterations

data:
  imagenet_dir: "/dataset/imagenet/train"
  class_folder: null  # Auto-select first class, or specify like "n01440764"
  class_id: 281  # ImageNet class: tabby cat
```

## Customization

Edit `debug_config.yaml` to change:
- Model architecture (decoder depth, embedding dimensions)
- Training hyperparameters (learning rate, iterations)
- SSL encoder mode (freeze/lora/full)
- Denoiser configuration
- **Sampling frequency**: `sample_every: 1000` (sample every N iterations, 0 to disable)

## Output Files

After running, check the `debug_outputs/` directory:
- `original_image.png` - The input ImageNet image
- `sampled_final.png` - The final generated image
- `sample_iter_NNNNNN.png` - Intermediate samples during training
- `comparison.png` - Side-by-side comparison (run `python visualize_results.py`)
- `progression_grid.png` - Grid of samples over training (run `python visualize_progression.py`)
- `progression_comparison.png` - Original → Training → Final (run `python visualize_progression.py`)

## Troubleshooting

**CUDA out of memory?**
- Use smaller model: `dino_model: "dinov2_vits14"` (already set)
- Reduce batch_mul: `denoiser_batch_mul: 1` (already set)

**Slow?**
- Reduce iterations: `num_iterations: 50`
- Reduce sampling steps when testing

**Import errors?**
- Make sure you're in the correct directory
- Check that all model files exist (sslgen.py, denoiser.py, lora.py)
