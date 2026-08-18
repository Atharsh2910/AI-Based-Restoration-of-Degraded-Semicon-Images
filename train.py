#!/usr/bin/env python
"""
train.py -- reproduces training from scratch on your local machine.

Expects a dataset laid out as:

    <data-dir>/train/GT/*.npy          (clean, high-res targets)
    <data-dir>/train/NoisyLR/*.npy     (noisy, low-res inputs; exactly half the
                                         GT resolution in each spatial dim)
    <data-dir>/test/NoisyLR/*.npy      (optional -- test inputs to run inference
                                         on after training)

Files are matched between GT/ and NoisyLR/ by filename stem.

Usage:
    python train.py --data-dir /path/to/data --output-dir ./models --epochs 80

At the end, writes:
    <output-dir>/best.pt                 (best checkpoint, EMA + raw weights)
    <output-dir>/model_config.json       (architecture + inference config, read by run.py)
    <output-dir>/requirements.txt        (pip freeze of the training environment)
    <output-dir>/training_log.json       (per-epoch train/val history)
    <output-dir>/restored_test.npy       (only if --test-dir has data)

No internet access is required except the one-time download of the LPIPS
perceptual-loss backbone (AlexNet weights) on first run, which is only used
during training for the loss/validation metrics -- NOT at inference time in
run.py. If you don't have internet access when training, set --no-lpips to
train without it (Charbonnier + SSIM + edge + FFT losses only).
"""
import argparse
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.cuda.amp import autocast

# Use bfloat16 (same exponent range as fp32) instead of float16 for AMP.
# float16 autocast is prone to overflow/NaN in this model (LayerNorm variance,
# FFT loss, SSIM division), especially on GPUs -- bf16 avoids that without
# needing a GradScaler. Falls back cleanly on GPUs/CPUs that don't support it.
AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else None

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models.network import build_model, DEFAULT_MODEL_CONFIG
from models.preprocessing import (
    load_npy, image_to_chw, load_image_chw, cv2_classical_prior,
    add_cv2_prior_channels, classical_restore_np,
)
from models.inference import enhanced_predict, tiled_predict


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Train the restoration model from scratch.")
    p.add_argument("--data-dir", type=str, required=True,
                    help="Root dir containing train/GT, train/NoisyLR, and optionally test/NoisyLR.")
    p.add_argument("--output-dir", type=str, default="./models",
                    help="Where to write checkpoints/config/requirements.txt.")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--no-lpips", action="store_true",
                    help="Disable the LPIPS perceptual loss/metric (avoids the one-time "
                         "AlexNet weight download; needed if training offline).")
    p.add_argument("--use-grad-checkpoint", action="store_true", default=True)
    p.add_argument("--no-grad-checkpoint", dest="use_grad_checkpoint", action="store_false")
    return p.parse_args()


# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------
# Synthetic degradation / augmentation (training-time only)
# --------------------------------------------------------------------------
def _degrade_channel_2d(ch2d, severity):
    img = ch2d.astype(np.float32)
    ops = ["blur", "noise"]
    random.shuffle(ops)
    for op in ops:
        if op == "blur" and random.random() < 0.7:
            if random.random() < 0.5:
                k = random.choice([3, 5])
                sigma = 0.1 + random.uniform(0.3, 1.2) * severity
                img = cv2.GaussianBlur(img, (k, k), sigmaX=sigma)
            else:
                k = random.choice([3, 5, 7])
                kernel = np.zeros((k, k), dtype=np.float32)
                kernel[k // 2, :] = 1.0
                angle = random.uniform(0, 180)
                M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), angle, 1)
                kernel = cv2.warpAffine(kernel, M, (k, k))
                s = kernel.sum()
                if s > 1e-6:
                    kernel /= s
                img = cv2.filter2D(img, -1, kernel)
        else:
            noise_type = random.choice(["speckle", "gaussian", "poisson"])
            if noise_type == "speckle":
                std = random.uniform(0.02, 0.25) * severity
                img = img * (1.0 + np.random.randn(*img.shape).astype(np.float32) * std)
            elif noise_type == "gaussian":
                std = random.uniform(0.01, 0.15) * severity
                img = img + np.random.randn(*img.shape).astype(np.float32) * std
            else:
                scale = random.uniform(20, 200)
                safe = np.clip(img, 0, None)
                img = np.random.poisson(safe * scale).astype(np.float32) / scale
    return img


def advanced_synthetic_degrade_np(gt_chw, severity=0.5):
    c, h, w = gt_chw.shape
    channels = [_degrade_channel_2d(gt_chw[i], severity) for i in range(c)]
    img = np.stack(channels, axis=-1)
    interp = random.choice([cv2.INTER_CUBIC, cv2.INTER_LINEAR, cv2.INTER_AREA, cv2.INTER_LANCZOS4])
    new_h, new_w = h // 2, w // 2
    down = cv2.resize(img, (new_w, new_h), interpolation=interp)
    if down.ndim == 2:
        down = down[..., None]
    down = down.transpose(2, 0, 1).astype(np.float32)
    return down.reshape(c, new_h, new_w)


def cutnoise_augment(n_patch, prob=1.0, max_regions=2):
    if random.random() > prob:
        return n_patch
    c, h, w = n_patch.shape
    out = n_patch.clone()
    for _ in range(random.randint(1, max_regions)):
        rh = random.randint(2, max(2, h // 8))
        rw = random.randint(2, max(2, w // 8))
        top = random.randint(0, max(0, h - rh))
        left = random.randint(0, max(0, w - rw))
        if random.random() < 0.5:
            val = random.choice([0.0, float(out.max()) + random.uniform(0.2, 0.6)])
            out[:, top:top + rh, left:left + rw] = val
        else:
            out[:, top:top + rh, left:left + rw] += torch.randn(c, rh, rw) * random.uniform(0.3, 0.8)
    return out


def edge_preservation_ratio(pred_chw01, gt_chw01, canny_lo=50, canny_hi=150):
    ratios = []
    for i in range(pred_chw01.shape[0]):
        p_u8 = (np.clip(pred_chw01[i], 0, 1) * 255).astype(np.uint8)
        g_u8 = (np.clip(gt_chw01[i], 0, 1) * 255).astype(np.uint8)
        p_edges = cv2.Canny(p_u8, canny_lo, canny_hi) > 0
        g_edges = cv2.Canny(g_u8, canny_lo, canny_hi) > 0
        if g_edges.sum() == 0:
            continue
        ratios.append(np.logical_and(p_edges, g_edges).sum() / g_edges.sum())
    return float(np.mean(ratios)) if ratios else 0.0


# --------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------
PATCH_SCHEDULE = [64, 80, 96]
CURRENT_EPOCH = {"e": 0}


def patch_size_for_epoch(epoch):
    return PATCH_SCHEDULE[epoch % len(PATCH_SCHEDULE)]


def curriculum_severity(total_epochs):
    return min(1.0, CURRENT_EPOCH["e"] / max(1, total_epochs * 0.5))


class KLAPatchDataset(Dataset):
    def __init__(self, pairs, use_prior, synth_prob=0.35, cutnoise_prob=0.25,
                 use_synth=True, total_epochs=80):
        self.pairs = list(pairs)
        self.patch = PATCH_SCHEDULE[0]
        self.use_prior = use_prior
        self.synth_prob = synth_prob
        self.cutnoise_prob = cutnoise_prob
        self.use_synth = use_synth
        self.total_epochs = total_epochs
        self.epoch = 0

    def set_epoch(self, e):
        self.epoch = e
        self.patch = patch_size_for_epoch(e)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        noisy_path, gt_path = self.pairs[idx]
        n_img = torch.from_numpy(load_image_chw(noisy_path, clip_gt=False))
        g_img = torch.from_numpy(load_image_chw(gt_path, clip_gt=True))

        p = self.patch
        _, H, W = n_img.shape
        top = random.randint(0, max(0, H - p))
        left = random.randint(0, max(0, W - p))
        n_patch = n_img[:, top:top + p, left:left + p]
        g_patch = g_img[:, top * 2:top * 2 + p * 2, left * 2:left * 2 + p * 2]

        if n_patch.shape[-2:] != (p, p):
            n_patch = F.pad(n_patch, (0, p - n_patch.shape[-1], 0, p - n_patch.shape[-2]))
        if g_patch.shape[-2:] != (2 * p, 2 * p):
            g_patch = F.pad(g_patch, (0, 2 * p - g_patch.shape[-1], 0, 2 * p - g_patch.shape[-2]))

        if random.random() < 0.5:
            n_patch = torch.flip(n_patch, dims=[-1]); g_patch = torch.flip(g_patch, dims=[-1])
        if random.random() < 0.5:
            n_patch = torch.flip(n_patch, dims=[-2]); g_patch = torch.flip(g_patch, dims=[-2])
        k = random.randint(0, 3)
        n_patch = torch.rot90(n_patch, k, dims=[-2, -1])
        g_patch = torch.rot90(g_patch, k, dims=[-2, -1])

        if self.use_synth and random.random() < self.synth_prob:
            severity = curriculum_severity(self.total_epochs)
            synth_np = advanced_synthetic_degrade_np(g_patch.numpy(), severity=severity)
            n_patch = torch.from_numpy(synth_np)

        n_patch = cutnoise_augment(n_patch, prob=self.cutnoise_prob)

        if self.use_prior:
            final_input = torch.from_numpy(add_cv2_prior_channels(n_patch.numpy()))
        else:
            final_input = n_patch

        return final_input.float(), g_patch.float()


class KLAFullImageDataset(Dataset):
    """No cropping, no synthetic augmentation -- used for validation/test."""
    def __init__(self, noisy_files, use_prior, gt_files=None):
        self.noisy_files = list(noisy_files)
        self.use_prior = use_prior
        self.gt_files = list(gt_files) if gt_files is not None else None

    def __len__(self):
        return len(self.noisy_files)

    def __getitem__(self, idx):
        n_np = load_image_chw(self.noisy_files[idx], clip_gt=False)
        if self.use_prior:
            n_np = add_cv2_prior_channels(n_np)
        n_img = torch.from_numpy(n_np).float()
        if self.gt_files is not None:
            g_img = torch.from_numpy(load_image_chw(self.gt_files[idx], clip_gt=True)).float()
            return n_img, g_img
        return n_img, torch.tensor(-1)


# --------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------
class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        return torch.mean(torch.sqrt((pred - target) ** 2 + self.eps ** 2))


def sobel_gradients(x):
    kx = torch.tensor([[1., 0., -1.], [2., 0., -2.], [1., 0., -1.]], device=x.device).view(1, 1, 3, 3)
    ky = torch.tensor([[1., 2., 1.], [0., 0., 0.], [-1., -2., -1.]], device=x.device).view(1, 1, 3, 3)
    c = x.shape[1]
    kx = kx.repeat(c, 1, 1, 1)
    ky = ky.repeat(c, 1, 1, 1)
    gx = F.conv2d(x, kx, padding=1, groups=c)
    gy = F.conv2d(x, ky, padding=1, groups=c)
    return gx, gy


class SobelEdgeLoss(nn.Module):
    def forward(self, pred, target):
        pgx, pgy = sobel_gradients(pred)
        tgx, tgy = sobel_gradients(target)
        return F.l1_loss(pgx, tgx) + F.l1_loss(pgy, tgy)


def gaussian_window(window_size, sigma, device):
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window = g.unsqueeze(0) * g.unsqueeze(1)
    return window.unsqueeze(0).unsqueeze(0)


class SSIMLoss(nn.Module):
    """1 - SSIM, computed with a Gaussian window (standard SSIM formulation)."""
    def __init__(self, window_size=11):
        super().__init__()
        self.window_size = window_size
        self._cache = {}

    def forward(self, pred, target):
        c = pred.shape[1]
        key = (pred.device, c)
        if key not in self._cache:
            w = gaussian_window(self.window_size, 1.5, pred.device).repeat(c, 1, 1, 1)
            self._cache[key] = w
        window = self._cache[key]
        pad = self.window_size // 2
        mu1 = F.conv2d(pred, window, padding=pad, groups=c)
        mu2 = F.conv2d(target, window, padding=pad, groups=c)
        mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
        sigma1_sq = F.conv2d(pred * pred, window, padding=pad, groups=c) - mu1_sq
        sigma2_sq = F.conv2d(target * target, window, padding=pad, groups=c) - mu2_sq
        sigma12 = F.conv2d(pred * target, window, padding=pad, groups=c) - mu1_mu2
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        return 1.0 - ssim_map.mean()


class HighFreqFFTLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self._cache = {}

    def _radius_weight(self, h, w, device):
        key = (h, w, device)
        if key not in self._cache:
            fy = torch.fft.fftfreq(h, device=device).view(-1, 1)
            fx = torch.fft.fftfreq(w, device=device).view(1, -1)
            radius = torch.sqrt(fy ** 2 + fx ** 2)
            weight = 1.0 + 2.0 * (radius / radius.max().clamp(min=1e-8))
            self._cache[key] = weight.view(1, 1, h, w)
        return self._cache[key]

    def forward(self, pred, target):
        pred_fft = torch.fft.fft2(pred, norm="ortho")
        target_fft = torch.fft.fft2(target, norm="ortho")
        w = self._radius_weight(pred.shape[-2], pred.shape[-1], pred.device)
        return (torch.abs(pred_fft - target_fft) * w).mean()


class LPIPSLoss(nn.Module):
    """Optional perceptual loss. Requires the `lpips` package, which downloads
    pretrained AlexNet weights the first time it's used. Disable with --no-lpips
    if you don't have internet access for that one-time download."""
    def __init__(self, device):
        super().__init__()
        import lpips as lpips_lib
        self.net = lpips_lib.LPIPS(net="alex").to(device)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.net.eval()

    def forward(self, pred, target):
        p = pred.repeat(1, 3, 1, 1) if pred.shape[1] == 1 else pred
        t = target.repeat(1, 3, 1, 1) if target.shape[1] == 1 else target
        return self.net(p * 2 - 1, t * 2 - 1).mean()


class CombinedLoss(nn.Module):
    def __init__(self, w, device, use_lpips=True):
        super().__init__()
        self.charb = CharbonnierLoss()
        self.ssim = SSIMLoss(window_size=11)
        self.edge = SobelEdgeLoss()
        self.fft = HighFreqFFTLoss()
        self.use_lpips = use_lpips
        self.lpips = LPIPSLoss(device) if use_lpips else None
        self.w = dict(w)

    def _single(self, pred, target):
        pred_c = torch.clamp(pred, 0.0, 1.0)
        l_charb = self.charb(pred, target)
        l_ssim = self.ssim(pred_c, target)
        l_edge = self.edge(pred, target)
        l_fft = self.fft(pred, target)
        l_lpips = self.lpips(pred_c, target) if self.use_lpips else torch.zeros((), device=pred.device)
        total = (self.w["W_CHARBONNIER"] * l_charb + self.w["W_SSIM"] * l_ssim +
                 self.w["W_EDGE"] * l_edge + self.w["W_FFT"] * l_fft + self.w["W_LPIPS"] * l_lpips)
        return total, {"charb": l_charb.item(), "ssim": l_ssim.item(), "edge": l_edge.item(),
                        "fft": l_fft.item(), "lpips": l_lpips.item() if self.use_lpips else 0.0}

    def forward(self, pred, target, aux_preds=None):
        total, logs = self._single(pred, target)
        if aux_preds:
            aux_w = self.w.get("W_AUX", 0.3) / len(aux_preds)
            for aux in aux_preds:
                aux_total, _ = self._single(aux, target)
                total = total + aux_w * aux_total
        logs["total"] = total.item()
        return total, logs


def update_loss_schedule(criterion, loss_cfg, total_epochs, epoch):
    warmup_epochs = max(1, int(total_epochs * loss_cfg["PERCEPTUAL_WARMUP_FRAC"]))
    fraction = min(1.0, epoch / warmup_epochs)
    criterion.w["W_CHARBONNIER"] = loss_cfg["W_CHARBONNIER"]
    criterion.w["W_FFT"] = loss_cfg["W_FFT"]
    criterion.w["W_SSIM"] = loss_cfg["W_SSIM"] * fraction
    criterion.w["W_EDGE"] = loss_cfg["W_EDGE_MIN"] + (loss_cfg["W_EDGE"] - loss_cfg["W_EDGE_MIN"]) * fraction
    criterion.w["W_LPIPS"] = loss_cfg["W_LPIPS"] * fraction
    criterion.w["W_AUX"] = loss_cfg["W_AUX"]


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def compute_psnr(pred, target, max_val=1.0):
    mse = F.mse_loss(pred, target).item()
    return 100.0 if mse == 0 else 10 * math.log10((max_val ** 2) / mse)


def compute_ssim(pred, target, ssim_module):
    return (1.0 - ssim_module(pred, target)).item()


@torch.no_grad()
def evaluate_metrics(pred, target, ssim_module, lpips_module=None):
    psnr = compute_psnr(pred, target)
    ssim = compute_ssim(pred, target, ssim_module)
    lp = lpips_module(pred, target).item() if lpips_module is not None else 0.0
    edge = edge_preservation_ratio(pred[0].detach().cpu().numpy(), target[0].detach().cpu().numpy())
    return {"psnr": psnr, "ssim": ssim, "lpips": lp, "edge": edge}


# --------------------------------------------------------------------------
# EMA
# --------------------------------------------------------------------------
class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k] = v.detach().clone()

    def apply_to(self, model):
        model.load_state_dict(self.shadow, strict=True)


def composite_score(m):
    return m["ssim"] - m["lpips"] + 0.01 * m["psnr"]


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Torch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
    print("Device:", device)
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir
    best_ckpt_path = ckpt_dir / "best.pt"

    train_gt_dir = data_dir / "train" / "GT"
    train_noisy_dir = data_dir / "train" / "NoisyLR"
    test_noisy_dir = data_dir / "test" / "NoisyLR"

    gt_files = sorted(train_gt_dir.rglob("*.npy"))
    noisy_files = sorted(train_noisy_dir.rglob("*.npy"))
    assert gt_files, f"No GT .npy files found under {train_gt_dir}"
    assert noisy_files, f"No NoisyLR .npy files found under {train_noisy_dir}"

    gt_map = {p.stem: p for p in gt_files}
    noisy_map = {p.stem: p for p in noisy_files}
    common_ids = sorted(set(gt_map) & set(noisy_map))
    assert common_ids, "No matching GT/NoisyLR training pairs found (filename stems must match)."
    all_pairs = [(noisy_map[i], gt_map[i]) for i in common_ids]
    print(f"Matched training pairs: {len(all_pairs)}")

    test_noisy_files = sorted(test_noisy_dir.rglob("*.npy")) if test_noisy_dir.exists() else []
    print(f"Test files found: {len(test_noisy_files)}")

    # --- Detect channels + confirm 2x resolution -------------------------
    noisy_sample = load_image_chw(all_pairs[0][0], clip_gt=False)
    gt_sample = load_image_chw(all_pairs[0][1], clip_gt=True)
    lr_h, lr_w = noisy_sample.shape[-2:]
    gt_h, gt_w = gt_sample.shape[-2:]
    assert gt_h == 2 * lr_h and gt_w == 2 * lr_w, \
        f"GT should be exactly 2x NoisyLR: LR={lr_h}x{lr_w} GT={gt_h}x{gt_w}"
    in_ch = noisy_sample.shape[0]
    print(f"Detected raw input channels: {in_ch} | confirmed GT is exactly 2x NoisyLR")

    # --- Model config ------------------------------------------------------
    model_cfg = dict(DEFAULT_MODEL_CONFIG)
    model_cfg["IN_CH"] = in_ch
    model_cfg["USE_GRAD_CHECKPOINT"] = args.use_grad_checkpoint
    use_prior = model_cfg["USE_CV2_PRIOR"]

    loss_cfg = {
        "W_CHARBONNIER": 1.0, "W_SSIM": 0.30, "W_EDGE": 0.20, "W_EDGE_MIN": 0.05,
        "W_FFT": 0.08, "W_LPIPS": 0.10 if not args.no_lpips else 0.0, "W_AUX": 0.3,
        "PERCEPTUAL_WARMUP_FRAC": 0.3,
    }

    # --- 80/20 split ---------------------------------------------------
    n_total = len(all_pairs)
    n_val = max(1, int(n_total * args.val_split))
    n_train = n_total - n_val
    rng = np.random.default_rng(args.seed)
    indices = np.arange(n_total)
    rng.shuffle(indices)
    train_pairs = [all_pairs[i] for i in indices[:n_train]]
    val_pairs = [all_pairs[i] for i in indices[n_train:]]
    print(f"Train: {len(train_pairs)} | Val: {len(val_pairs)}")

    # --- Datasets / loaders ---------------------------------------------
    train_ds = KLAPatchDataset(train_pairs, use_prior=use_prior, total_epochs=args.epochs)
    val_ds = KLAFullImageDataset([p[0] for p in val_pairs], use_prior=use_prior,
                                  gt_files=[p[1] for p in val_pairs])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
                               drop_last=True, persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                             num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
                             persistent_workers=args.num_workers > 0)

    # --- Model / EMA / optimizer / loss ----------------------------------
    model = build_model(model_cfg, device=device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params/1e6:.2f}M")

    ema = EMA(model, decay=0.999)
    ema_model = build_model(model_cfg, device=device, use_grad_checkpoint=False)
    ema.apply_to(ema_model)
    ema_model.eval()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # bf16 needs no loss scaling; fp16 (older GPUs without bf16 support) still does.
    use_fp16_scaler = torch.cuda.is_available() and AMP_DTYPE is None
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16_scaler)
    if torch.cuda.is_available():
        print(f"AMP: {'bfloat16' if AMP_DTYPE is not None else ('float16' if use_fp16_scaler else 'disabled')}")

    warmup_epochs, min_lr = 5, 1e-6

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / max(1, warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, args.epochs - warmup_epochs)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        min_ratio = min_lr / args.lr
        return min_ratio + (1 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    criterion = CombinedLoss(loss_cfg, device, use_lpips=not args.no_lpips).to(device)
    update_loss_schedule(criterion, loss_cfg, args.epochs, epoch=0)
    ssim_module = SSIMLoss(window_size=11).to(device)
    lpips_eval = None
    if not args.no_lpips:
        import lpips as lpips_lib
        lpips_eval = lpips_lib.LPIPS(net="alex").to(device).eval()
        for p in lpips_eval.parameters():
            p.requires_grad_(False)

        def _lpips_eval_fn(pred, target):
            p_ = pred.repeat(1, 3, 1, 1) if pred.shape[1] == 1 else pred
            t_ = target.repeat(1, 3, 1, 1) if target.shape[1] == 1 else target
            return lpips_eval(p_ * 2 - 1, t_ * 2 - 1).mean()
    else:
        _lpips_eval_fn = None

    def amp_ctx():
        if not torch.cuda.is_available():
            return autocast(enabled=False)
        if AMP_DTYPE is not None:
            return autocast(dtype=AMP_DTYPE)
        return autocast(enabled=True)  # fp16 fallback for GPUs without bf16 support

    # --- Train / validate loops -------------------------------------------
    def train_one_epoch(epoch):
        model.train()
        train_loader.dataset.set_epoch(epoch)
        CURRENT_EPOCH["e"] = epoch
        running, n_ok, n_skipped, n_nan = {}, 0, 0, 0
        for step, (noisy, gt) in enumerate(train_loader):
            noisy, gt = noisy.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            try:
                optimizer.zero_grad(set_to_none=True)
                with amp_ctx():
                    pred, aux_preds = model(noisy, return_aux=model_cfg["DEEP_SUPERVISION"])
                # Loss computed in fp32 regardless of autocast -- FFT/SSIM/LayerNorm
                # are numerically fragile in reduced precision.
                pred32 = pred.float()
                aux32 = [a.float() for a in aux_preds] if aux_preds else aux_preds
                loss, logs = criterion(pred32, gt, aux_preds=aux32)

                if not torch.isfinite(loss):
                    n_nan += 1
                    optimizer.zero_grad(set_to_none=True)
                    if n_nan <= 5:
                        print(f"  [epoch {epoch+1} step {step}] non-finite loss ({logs}) -- skipped batch")
                    continue

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(grad_norm):
                    n_nan += 1
                    optimizer.zero_grad(set_to_none=True)
                    scaler.update()  # keep scaler state consistent even though we skip the step
                    if n_nan <= 5:
                        print(f"  [epoch {epoch+1} step {step}] non-finite grad norm -- skipped batch")
                    continue
                scaler.step(optimizer)
                scaler.update()
                ema.update(model)
                ema.apply_to(ema_model)
                for k, v in logs.items():
                    running[k] = running.get(k, 0.0) + v
                n_ok += 1
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad(set_to_none=True)
                del noisy, gt
                gc.collect(); torch.cuda.empty_cache()
                n_skipped += 1
                print(f"  [epoch {epoch+1} step {step}] CUDA OOM -- skipped batch")
                continue
            if step > 0 and step % 50 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
        if n_skipped:
            print(f"  epoch {epoch+1}: {n_skipped} batch(es) skipped due to OOM")
        if n_nan:
            print(f"  epoch {epoch+1}: {n_nan} batch(es) skipped due to non-finite loss/grad")
        if n_ok == 0:
            raise RuntimeError(
                f"Every batch in epoch {epoch+1} produced a non-finite loss or gradient. "
                f"Try a lower --lr, or pass --no-lpips to rule out the perceptual loss."
            )
        return {k: v / max(1, n_ok) for k, v in running.items()}

    @torch.no_grad()
    def validate(eval_model):
        eval_model.eval()
        agg = {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0, "edge": 0.0}
        n = 0
        for noisy, gt in val_loader:
            noisy, gt = noisy.to(device), gt.to(device)
            with amp_ctx():
                pred = eval_model(noisy, return_aux=False)
            m = evaluate_metrics(pred.float(), gt.float(), ssim_module, _lpips_eval_fn)
            for k in agg:
                agg[k] += m[k]
            n += 1
        return {k: v / max(1, n) for k, v in agg.items()}

    history = {"train": [], "val": []}
    best_score = -1e9
    print(f"\nStarting training for {args.epochs} epochs...\n")
    for epoch in range(args.epochs):
        t0 = time.time()
        update_loss_schedule(criterion, loss_cfg, args.epochs, epoch)
        if epoch > 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        train_logs = train_one_epoch(epoch)
        scheduler.step()
        history["train"].append(train_logs)

        log_line = (f"Epoch {epoch+1}/{args.epochs} | lr={optimizer.param_groups[0]['lr']:.2e} | "
                    f"patch={train_ds.patch} | loss={train_logs['total']:.4f} | "
                    f"{time.time()-t0:.1f}s")

        val_metrics = validate(ema_model)
        history["val"].append({"epoch": epoch, **val_metrics})
        score = composite_score(val_metrics)
        log_line += (f" || val(EMA) PSNR={val_metrics['psnr']:.2f} SSIM={val_metrics['ssim']:.4f} "
                     f"LPIPS={val_metrics['lpips']:.4f} EDGE={val_metrics['edge']:.4f}")
        if score > best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "ema": ema.shadow, "epoch": epoch,
                        "val_metrics": val_metrics, "model_config": model_cfg},
                       best_ckpt_path)
            log_line += "  [saved best]"
        print(log_line)

    with open(output_dir / "training_log.json", "w") as f:
        json.dump(history, f, indent=2)

    # --- Load best checkpoint, auto-select TTA/IBP on validation -----------
    if not best_ckpt_path.exists():
        raise RuntimeError(
            f"No checkpoint was ever saved to {best_ckpt_path} -- every epoch's "
            f"validation score was non-finite (see 'val(EMA) ... NaN' lines above). "
            f"This usually means the loss diverged during training. Try: a lower "
            f"--lr, --no-lpips (rules out the perceptual loss), or check your GT/"
            f"NoisyLR data for values outside a sane range."
        )
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["ema"])
    model.eval()
    print(f"\nLoaded best checkpoint from epoch {ckpt['epoch']+1} | val metrics: {ckpt['val_metrics']}")

    @torch.no_grad()
    def validate_variant(use_tta, use_ibp):
        agg = {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0, "edge": 0.0}
        n = 0
        for noisy, gt in val_loader:
            noisy, gt = noisy.to(device), gt.to(device)
            pred = enhanced_predict(model, noisy, raw_ch=model_cfg["IN_CH"], use_prior=use_prior,
                                     use_tta=use_tta, use_ibp=use_ibp,
                                     ibp_iters=model_cfg["IBP_ITERS"], ibp_alpha=model_cfg["IBP_ALPHA"])
            m = evaluate_metrics(pred, gt, ssim_module, _lpips_eval_fn)
            for k in agg:
                agg[k] += m[k]
            n += 1
        return {k: v / max(1, n) for k, v in agg.items()}

    plain_m = validate_variant(False, False)
    tta_m = validate_variant(True, False)
    tta_ibp_m = validate_variant(True, True)
    variants = {"plain": plain_m, "tta": tta_m, "tta_ibp": tta_ibp_m}
    best_variant = max(variants, key=lambda k: composite_score(variants[k]))
    use_tta_final = best_variant in ("tta", "tta_ibp")
    use_ibp_final = best_variant == "tta_ibp"
    print(f"\nAuto-selected test-time config: '{best_variant}' (TTA={use_tta_final}, IBP={use_ibp_final})")
    for name, m in variants.items():
        print(f"  {name:10s} PSNR={m['psnr']:.2f} SSIM={m['ssim']:.4f} LPIPS={m['lpips']:.4f} EDGE={m['edge']:.4f}")

    model_cfg["USE_TTA"] = use_tta_final
    model_cfg["USE_IBP_REFINE"] = use_ibp_final
    model_cfg["USE_GRAD_CHECKPOINT"] = False  # always off for inference

    # Re-save checkpoint with the finalized inference config embedded.
    ckpt["model_config"] = model_cfg
    torch.save(ckpt, best_ckpt_path)

    with open(output_dir / "model_config.json", "w") as f:
        json.dump(model_cfg, f, indent=2)

    with open(output_dir / "requirements.txt", "w") as f:
        f.write(subprocess.run([sys.executable, "-m", "pip", "freeze"],
                                capture_output=True, text=True).stdout)

    print(f"\nSaved best checkpoint to {best_ckpt_path}")
    print(f"Saved inference config to {output_dir / 'model_config.json'}")

    # --- Optional: run inference on the test set --------------------------
    if test_noisy_files:
        test_out_dir = output_dir.parent / "restored_test_outputs" if output_dir.name == "models" \
            else output_dir / "restored_test_outputs"
        test_out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nRunning inference on {len(test_noisy_files)} test file(s) -> {test_out_dir}")
        model.eval()
        for path in test_noisy_files:
            n_np = load_image_chw(path, clip_gt=False)
            if use_prior:
                n_np = add_cv2_prior_channels(n_np)
            x = torch.from_numpy(n_np.astype(np.float32)).unsqueeze(0).to(device)
            pred = tiled_predict(model, x, raw_ch=model_cfg["IN_CH"], use_prior=use_prior,
                                  tile=model_cfg["TILE_SIZE"], overlap=model_cfg["TILE_OVERLAP"],
                                  use_tta=use_tta_final, use_ibp=use_ibp_final,
                                  ibp_iters=model_cfg["IBP_ITERS"], ibp_alpha=model_cfg["IBP_ALPHA"])
            pred = pred.float().cpu().numpy()[0]
            pred = np.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=0.0)
            pred = np.clip(pred, 0.0, 1.0).astype(np.float32)
            if pred.shape[0] == 1:
                pred = pred[0]
            np.save(test_out_dir / path.name, pred)
        print("Done.")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
