# AI-Based Restoration of Degraded Images for Semiconductor Inspection

In semiconductor manufacturing, microscopic inspection images are used to measure and verify chip quality at every stage of production. These images must be extremely sharp and clean because a single pixel of noise or a small loss of detail can hide a defect that causes a chip to fail.

In practice, inspection images are often degraded by two types of signal loss:

- **Speckle Noise** — Random pixel-level noise that can actually push pixel values beyond the true image range, meaning some pixels appear brighter or darker than they actually are in reality.
- **Spatial Resolution Reduction** — The image has been "shrunk" (downsampled), losing fine detail. A $512 \times 512$ pixel ground truth image becomes a blurry $256 \times 256$ pixel image, or a $256 \times 256$ becomes $128 \times 128$.

Through this project, we are proposing a methodology to tackle the noise in the image, upsample and restore the degraded image, tackling the bottleneck of image processing speed vs restoration quality. We propose a hybrid pipeline combining NAFNet and Restormer, with Multi-DConv Head Attention and Gated Feed-Forward Networks. Our proposed Attention-Guided NAFNet model surpasses the performance of ResNet-50 with attention and standard NAFNet models.

Our dataset consists of 3,200 training pairs stratified into 4 clusters and 400 test images. Trained on 8.52M parameters, our proposed architecture achieved a maximum PSNR of $33.59\text{ dB}$, $0.7884$ SSIM, $0.2465$ LPIPS, and a $0.738$ edge preservation ratio with a per-image processing time of $23\text{ ms}$ on a Kaggle T4 GPU.

Through our results, we suggest that cross-channel attention with gated feed-forward networks provides a good restoration, establishing an effective tradeoff between compute power and restoration quality for real-time image restorations.

## Quick Start

### Installation

```bash
# Clone the repo
git clone https://github.com/Faulty-Bytes/faultybytes-KLA_Hackathon.git
cd faultybytes-KLA_Hackathon

# Pull the model weights through Git LFS
git lfs pull

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install PyTorch (choose your CUDA version or CPU)
# For CUDA 13.2:
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu132
# For CPU only:
# pip install torch==2.13.0

# Install remaining dependencies
pip install -r requirements.txt
```

### Run Inference

```bash
python run.py <input-dir> <output-dir>
```

**Example:**
```bash
python run.py ./data/test/NoisyLR ./restored_outputs
```

This will:
- Read every `.npy` file from `<input-dir>`
- Process each image through the restoration model
- Write restored `.npy` files to `<output-dir>` with **2x resolution**
- Automatically use GPU if available, otherwise fall back to CPU

---

## Repository Structure

```
faultybytes-KLA_Hackathon/
├── run.py                      # Standalone inference script
├── train.py                    # Training script (reproduces model from scratch)
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── models/
    ├── network.py              # Model architecture (NAFNet + Restormer + refinement)
    ├── preprocessing.py        # .npy I/O and OpenCV prior helpers
    ├── inference.py            # Tiled inference, TTA, and IBP utilities
    ├── best.pt                 # Trained model weights (created by train.py)
    └── model_config.json       # Model architecture and inference settings
```

---

## Inference (run.py)

### Usage

```bash
python run.py <input-dir> <output-dir>
```

### Input Format

- **Location**: Any directory containing `.npy` files
- **Shape**: `(H, W)` or `(H, W, 1)` — single-channel grayscale
- **Values**: Float or int, any range (will be normalized internally)
- **Data type**: NumPy `.npy` format

### Output Format

- **Location**: `<output-dir>` (created if it doesn't exist)
- **Shape**: `(H*2, W*2)` — 2x upscaled grayscale
- **Values**: Float32, clamped to `[0, 1]`, no NaN/Inf
- **Naming**: Same filename as input (e.g., `input.npy` → `input.npy`)

### Features

- **Fully offline**: No internet access, API keys, or external downloads needed
- **Automatic device selection**: Uses GPU if `torch.cuda.is_available()`, falls back to CPU
- **Memory efficient**: Large images are processed via tiled (overlapping) inference
  - Default tile size: 256×256 pixels
  - Tiles are blended seamlessly to avoid boundary artifacts
- **Test-time augmentation** (TTA): Optional 8-way geometric augmentation for better quality
- **Iterative back-projection** (IBP): Optional refinement against classical priors
  - Both TTA and IBP are auto-selected during training based on validation performance

### Example Workflow

```python
import numpy as np
from pathlib import Path

# Create a small test image
test_img = np.random.rand(128, 128).astype(np.float32)
Path("test_input").mkdir(exist_ok=True)
np.save("test_input/sample.npy", test_img)

# Run inference
# python run.py test_input test_output

# Read the restored output
restored = np.load("test_output/sample.npy")
print(f"Input shape: {test_img.shape}, Output shape: {restored.shape}")
# Output: Input shape: (128, 128), Output shape: (256, 256)
```

---

## Training (train.py)

### Overview

Trains the restoration model from scratch on your own dataset. The training pipeline includes:
- **Progressive multi-scale training** with patches of 64, 80, and 96 pixels
- **Composite loss**: Charbonnier + SSIM + Sobel edge detection + frequency-weighted FFT + optional LPIPS
- **EMA weight averaging** for improved convergence
- **Automatic test-time enhancement selection** (validates plain vs. TTA vs. TTA+IBP)
- **Automatic checkpoint saving** and config generation

### Dataset Structure

```
<data-dir>/
├── train/
│   ├── GT/              # Clean, high-resolution ground truth images
│   │   ├── 0001.npy
│   │   ├── 0002.npy
│   │   └── ...
│   └── NoisyLR/         # Noisy, low-resolution inputs (exactly half GT resolution per axis)
│       ├── 0001.npy
│       ├── 0002.npy
│       └── ...
└── test/
    └── NoisyLR/         # Optional: test inputs (inference-only, no GT needed)
        ├── test_001.npy
        └── ...
```

**Important**: Files are matched by **filename stem** (e.g., `GT/0001.npy` pairs with `NoisyLR/0001.npy`).

### Quick Training Command

```bash
python train.py --data-dir /path/to/data --output-dir ./models --epochs 80
```

### Training Arguments

**Required:**
- `--data-dir` — Path to dataset directory (see structure above)
- `--output-dir` — Directory to save model, config, and logs

**Optional (with defaults):**
- `--batch-size` — Batch size (default: 8)
- `--lr` — Learning rate (default: 1e-3)
- `--epochs` — Number of training epochs (default: 100)
- `--num-workers` — Dataloader workers (default: 4)
- `--seed` — Random seed (default: 42)
- `--val-split` — Fraction reserved for validation (default: 0.2)
- `--no-lpips` — Disable LPIPS perceptual loss (avoids one-time AlexNet download)
- `--no-grad-checkpoint` — Disable gradient checkpointing (uses more GPU memory but faster training)

### Training Process

1. **Data loading**: Creates 80/20 train/val split from `train/` directory
2. **Augmentation**: Multi-scale patches, random crops, geometric transformations
3. **Loss computation**: Combines Charbonnier, SSIM, Sobel, frequency, and optional perceptual loss
4. **Optimization**: Adam with cosine LR decay and warmup
5. **Validation**: Every epoch evaluates on validation set
6. **Model selection**: After training, evaluates plain / TTA / TTA+IBP variants and auto-selects best
7. **Outputs**:
   - `models/best.pt` — Model weights (both raw and EMA)
   - `models/model_config.json` — Architecture config and inference settings
   - `models/requirements.txt` — Pip freeze of training environment
   - `models/training_log.json` — Per-epoch loss/metric history
   - `models/restored_test/` — If test images exist, restored outputs are saved here

### GPU/CPU Behavior

- Automatically uses GPU if `torch.cuda.is_available()`
- Falls back to CPU if no GPU available (significantly slower)
- CPU training works but not recommended for large datasets

---

## Architecture Details

### Model Components

#### 1. **Encoder-Decoder U-Net (NAFNet)**
- 3-level hierarchical encoder with non-local attention fusion
- Symmetric decoder with skip connections
- Each level processes features at different scales

#### 2. **Restormer-style Bottleneck Transformer**
- Channel-attention transformer between encoder and decoder
- Captures long-range dependencies in feature space
- Efficient implementation for high-dimensional features

#### 3. **Unrolled Data-Consistency Refinement**
- 2 short refinement stages that refine the output using consistency with the classical prior
- Acts as a learned regularization step

#### 4. **Upsampling Head**
- PixelShuffle layer for 2x upsampling
- Residual connection to bicubic-upsampled input
- Ensures smooth integration with the upscaled signal

### Input Channels

By default, the model expects **2 channels per raw channel**:
1. **Original image** (raw pixel values)
2. **Classical prior** (bilateral-filtered version from OpenCV)

This dual-channel input provides both raw detail and smoothed structure, helping the network learn complementary information.

---

## Test-Time Enhancements (Auto-Selected)

### Test-Time Augmentation (TTA)
- Applies 8 geometric transformations (rotations: 0°, 90°, 180°, 270° × flips: yes, no)
- Restores each transformed version independently
- Averages predictions after reverse-transforming
- Improves quality but increases inference time ~8x

### Iterative Back-Projection (IBP)
- Refines restored output iteratively against the classical prior
- Each iteration:
  1. Downsamples prediction to original resolution
  2. Computes residual vs. original noisy input
  3. Applies correction step and upsamples back
  4. Blends with current prediction (controlled by `IBP_ALPHA`)
- Default: 10 iterations, α = 0.01
- Trades computation for accuracy

**At training end**, both plain, TTA-only, and TTA+IBP variants are validated. The config saved in `model_config.json` contains whichever combination scored best on the validation set.

---

## Configuration (model_config.json)

Auto-generated after training. Key parameters:

```json
{
  "IN_CH": 2,
  "OUT_CH": 1,
  "TILE_SIZE": 256,
  "TILE_OVERLAP": 32,
  "USE_CV2_PRIOR": true,
  "USE_TTA": false,
  "USE_IBP_REFINE": false,
  "IBP_ITERS": 10,
  "IBP_ALPHA": 0.01,
  "...": "other architecture params"
}
```


---

## Dependencies

See `requirements.txt`. Key packages:
- **torch** — Deep learning framework
- **numpy** — Array processing
- **opencv-python** — Classical image processing (bilateral filtering for priors)
- **pillow** — Image I/O
- **scikit-image** — Additional image utilities
- **(optional) lpips** — Perceptual loss during training
