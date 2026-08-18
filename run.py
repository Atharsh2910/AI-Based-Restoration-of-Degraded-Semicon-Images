#!/usr/bin/env python
"""
run.py -- standalone inference script.

Usage:
    python run.py <input-dir> <output-dir>

Reads every .npy file in <input-dir> (each a grayscale "NoisyLR" image, shape
(H,W) or (H,W,1)), runs the trained restoration model, and writes one restored
.npy file per input file (same filename) into <output-dir> (created if it
doesn't exist). Each output is a grayscale array with shape (H2,W2) (2x the
input resolution, matching training), values clamped to [0,1], with no NaN/Inf.

Runs fully offline: no internet access, API keys, or extra downloads are
required. Uses the GPU automatically if available, otherwise falls back to CPU.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# Make sure `models/` is importable regardless of the caller's working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.network import build_model, DEFAULT_MODEL_CONFIG
from models.preprocessing import load_npy, image_to_chw, add_cv2_prior_channels
from models.inference import tiled_predict

SCRIPT_DIR = Path(__file__).resolve().parent
MODELS_DIR = SCRIPT_DIR / "models"
CONFIG_PATH = MODELS_DIR / "model_config.json"
WEIGHTS_PATH = MODELS_DIR / "best.pt"


def load_config():
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r") as f:
            cfg = json.load(f)
        # Fill in any missing keys with defaults for forward-compatibility.
        merged = dict(DEFAULT_MODEL_CONFIG)
        merged.update(cfg)
        return merged
    print(f"WARNING: {CONFIG_PATH} not found, falling back to built-in default config.")
    return dict(DEFAULT_MODEL_CONFIG)


def load_model(cfg, device):
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(
            f"Model weights not found at {WEIGHTS_PATH}. Train the model first with "
            f"`python train.py ...` (see README.md), or place a checkpoint there."
        )
    model = build_model(cfg, device=device, use_grad_checkpoint=False)
    ckpt = torch.load(WEIGHTS_PATH, map_location=device)
    # Prefer EMA weights if present (that's what the training script validates/saves as best).
    state_dict = ckpt["ema"] if isinstance(ckpt, dict) and "ema" in ckpt else \
                 ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def prepare_input(path, cfg):
    """Load a single .npy file and turn it into a (1,C,H,W) float32 tensor
    matching the model's expected input layout."""
    arr = image_to_chw(load_npy(path))  # (raw_ch, H, W)
    if cfg["USE_CV2_PRIOR"]:
        arr = add_cv2_prior_channels(arr)  # (2*raw_ch, H, W)
    tensor = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0)  # (1,C,H,W)
    return tensor


def restore_one(model, x, cfg, device):
    x = x.to(device)
    pred = tiled_predict(
        model, x,
        raw_ch=cfg["IN_CH"], use_prior=cfg["USE_CV2_PRIOR"],
        tile=cfg["TILE_SIZE"], overlap=cfg["TILE_OVERLAP"],
        use_tta=cfg["USE_TTA"], use_ibp=cfg["USE_IBP_REFINE"],
        ibp_iters=cfg["IBP_ITERS"], ibp_alpha=cfg["IBP_ALPHA"],
    )
    pred = pred.float().cpu().numpy()[0]  # (raw_ch, H2, W2)
    pred = np.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=0.0)
    pred = np.clip(pred, 0.0, 1.0).astype(np.float32)
    # Output as grayscale (H, W) -- squeeze the single channel dim.
    if pred.shape[0] == 1:
        pred = pred[0]
    return pred


def main():
    parser = argparse.ArgumentParser(description="Run inference over a directory of .npy images.")
    parser.add_argument("input_dir", type=str, help="Directory containing input .npy files.")
    parser.add_argument("output_dir", type=str, help="Directory to write restored .npy files to.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_dir}")

    npy_files = sorted(input_dir.glob("*.npy"))
    if not npy_files:
        print(f"No .npy files found in {input_dir}.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    cfg = load_config()
    model = load_model(cfg, device)
    print(f"Loaded model from {WEIGHTS_PATH} ({sum(p.numel() for p in model.parameters())/1e6:.2f}M params)")
    print(f"Found {len(npy_files)} input file(s) in {input_dir}")

    n_ok, n_failed = 0, 0
    for i, path in enumerate(npy_files, 1):
        try:
            x = prepare_input(path, cfg)
            restored = restore_one(model, x, cfg, device)
            out_path = output_dir / path.name
            np.save(out_path, restored)
            n_ok += 1
            if i % 25 == 0 or i == len(npy_files):
                print(f"  [{i}/{len(npy_files)}] {path.name} -> {out_path.name}  shape={restored.shape}")
        except Exception as e:
            n_failed += 1
            print(f"  ERROR processing {path.name}: {e}")

    print(f"Done. {n_ok} restored, {n_failed} failed. Outputs written to {output_dir}")


if __name__ == "__main__":
    main()
