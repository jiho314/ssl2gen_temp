# Debug Training Script

This script performs a single-image overfitting test to verify the training pipeline works correctly.

## Purpose

Logical debugging: Train and test on a single image to ensure:
- Model initialization works
- Forward pass works
- Backward pass works
- Optimizer updates parameters
- Loss decreases (model can overfit)
- Sampling works

## Usage

```bash
cd /home/ljeadec31/opt/ssl2gen-top/ssl2gen
python train_debug.py
```

## Configuration

Edit [configs/debug_config.yaml](configs/debug_config.yaml) to modify:

### Model Settings
- `model.dino_model`: DINOv2 model variant (default: `dinov2_vits14`)
- `model.decoder_depth`: Number of decoder layers
- `model.sslenc_training_mode`: SSL encoder mode (`freeze`, `lora`, or `full`)

### Training Settings
- `training.num_iterations`: Number of training iterations (default: 100)
- `training.learning_rate`: Learning rate (default: 1e-4)
- `training.log_every`: Logging frequency (default: 10)

### Data Settings
- `data.class_id`: ImageNet class ID for debugging (default: 281 - tabby cat)

## Expected Output

The script will:
1. Load configuration from YAML
2. Initialize the model
3. Load a real ImageNet image
4. Train for N iterations
5. Show loss decreasing (overfitting)
6. Test sampling to generate an image
7. Save images to `debug_outputs/` directory

### Output Files

- `debug_outputs/original_image.png` - Input image from ImageNet
- `debug_outputs/sampled_image.png` - Generated image
- Run `python visualize_results.py` to create a side-by-side comparison

## Success Criteria

- Loss should decrease over iterations
- No errors during forward/backward pass
- Sampling completes without errors
- Model successfully overfits on the single image

## Notes

- Uses a smaller DINOv2 model (`vits14`) for faster debugging
- Trains on CPU if CUDA is not available
- Uses gradient clipping for stability
- All randomness is seeded for reproducibility
