# KLA Image Restoration -- NoisyLR -> 2x Restored -- RessurectAI

Hierarchical NAFNet U-Net + Restormer-style bottleneck transformer + unrolled
data-consistency refinement. Takes a noisy, low-resolution grayscale `.npy`
image and outputs a denoised image at **2x the input resolution**.

## Repository layout

```
faultybytes/
├── run.py                 # standalone inference: python run.py <input-dir> <output-dir>
├── train.py                # trains the model from scratch
├── requirements.txt
├── README.md
└── models/
    ├── network.py           # model architecture
    ├── preprocessing.py      # .npy IO + classical (OpenCV) prior helpers
    ├── inference.py           # TTA / IBP / tiled inference helpers
    ├── best.pt                # trained weights (produced by train.py)
    └── model_config.json      # architecture + inference config (produced by train.py)
```

## Setup

```bash
# Clone the repo
git clone https://github.com/Faulty-Bytes/ResurrectAI.git

# Pull the model weights through Git LFS
cd ResurrectAI
git lfs pull

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install PyTorch matching your CUDA version first, e.g. for CUDA 13.2:
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu132
# (CPU-only: pip install torch==2.13.0)

pip install -r requirements.txt
```

No API keys, accounts, or manual configuration are required. `run.py` does
not access the internet or download anything at runtime.

## Training (reproduces the model from scratch)

Expects your dataset laid out as:

```
<data-dir>/
├── train/
│   ├── GT/          *.npy   (clean, high-resolution targets)
│   └── NoisyLR/      *.npy   (noisy, low-resolution inputs -- exactly half
│                              the GT resolution in each spatial dimension)
└── test/
    └── NoisyLR/       *.npy   (optional -- test inputs to restore after training)
```

Files are matched between `GT/` and `NoisyLR/` by filename stem (i.e.
`GT/0001.npy` pairs with `NoisyLR/0001.npy`).

```bash
python train.py --data-dir /path/to/data --output-dir ./models --epochs 80
```

Useful flags:
- `--batch-size`, `--lr`, `--epochs`, `--num-workers`, `--seed`, `--val-split`
- `--no-lpips` -- disables the LPIPS perceptual loss/metric, which otherwise
  triggers a one-time download of pretrained AlexNet weights the first time
  you train. Use this if you don't have internet access during training.
- `--no-grad-checkpoint` -- disables gradient checkpointing (uses more GPU
  memory but trains faster) if you have a large enough GPU.

Training does an 80/20 train/val split, trains with multi-scale patches
(64/80/96px), progressive loss weighting (Charbonnier + SSIM + Sobel edge +
frequency-weighted FFT + optional LPIPS), an EMA of the weights, and
cosine LR decay with warmup. At the end it:
1. Evaluates plain / +TTA / +TTA+IBP on the validation set and auto-selects
   whichever variant scores best (this becomes the config `run.py` uses).
2. Saves `models/best.pt` (both raw and EMA weights) and
   `models/model_config.json` (architecture + inference settings).
3. Writes `models/requirements.txt` (a `pip freeze` of your training
   environment) and `models/training_log.json` (per-epoch history).
4. If `test/NoisyLR/` exists, runs inference on it and saves the restored
   outputs.

Training runs on GPU automatically if `torch.cuda.is_available()`, otherwise
falls back to CPU (much slower).

## Inference

```bash
python run.py <input-dir> <output-dir>
```

- Reads every `.npy` file in `<input-dir>`.
- Creates `<output-dir>` if it doesn't already exist.
- Writes one restored `.npy` file per input file, using the **same
  filename**.
- Each output is a grayscale array of shape `(H, W)`, values clamped to
  `[0, 1]`, with no NaN/Inf, at **2x the input resolution**.
- Uses the GPU automatically if available (`torch.cuda.is_available()`),
  otherwise runs on CPU.
- Fully offline: no internet access, API keys, or extra model downloads are
  needed at inference time (the model and all its weights live in `models/`).
- Large images are processed via tiled (chop-and-stitch) inference so memory
  use stays bounded regardless of input size.

Example:

```bash
python run.py ./data/test/NoisyLR ./restored_outputs
```

## How it works (brief)

- **Input**: each NoisyLR image is paired with a classical (bilateral-filter)
  prior computed on the fly with OpenCV, giving the network 2 input channels
  per raw channel.
- **Model**: a 3-level NAFNet encoder/decoder (U-Net) with skip connections,
  a Restormer-style channel-attention transformer bottleneck, followed by 2
  short "unrolled" data-consistency refinement stages, and a PixelShuffle
  upsampling head added to a bicubic-upsampled residual.
- **Test-time enhancements**: 8-way geometric test-time augmentation (TTA)
  and iterative back-projection (IBP) refinement against the classical
  prior, both optional and auto-selected at the end of training based on
  whichever combination validates best.
- **Tiling**: images larger than the configured tile size (default 256px)
  are split into overlapping tiles, restored independently, and blended
  back together -- this keeps GPU memory use bounded for arbitrarily large
  inputs.

## Troubleshooting

- **`FileNotFoundError: Model weights not found at models/best.pt`** -- you
  need to run `train.py` first (or place a compatible checkpoint at
  `models/best.pt` alongside a matching `models/model_config.json`).
- **CUDA out of memory during training** -- lower `--batch-size`, or add
  `--use-grad-checkpoint` (on by default) to trade compute for memory.
- **CUDA out of memory during inference** -- lower `TILE_SIZE` in
  `models/model_config.json` (default 256).
