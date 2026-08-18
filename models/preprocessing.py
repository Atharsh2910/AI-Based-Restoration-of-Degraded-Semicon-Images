"""
.npy IO + classical (OpenCV) prior-channel computation.
No internet access or downloads required -- pure numpy/OpenCV.
"""
import numpy as np
import cv2


def load_npy(path):
    """Load a .npy file that may store a raw array or a dict-wrapped array."""
    arr = np.load(path, allow_pickle=True)
    if isinstance(arr, np.ndarray) and arr.ndim == 0:
        try:
            arr = arr.item()
        except Exception:
            pass
    if isinstance(arr, dict):
        vals = [v for v in arr.values() if isinstance(v, np.ndarray)]
        if len(vals) != 1:
            raise ValueError(f"Could not identify image array in {path}. Keys: {list(arr.keys())}")
        arr = vals[0]
    return np.asarray(arr)


def image_to_chw(arr):
    """Normalize a (H,W), (H,W,1), (H,W,3), (1,H,W) or (3,H,W) array to (C,H,W) float32."""
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    elif arr.ndim == 3:
        if arr.shape[-1] in (1, 3):
            arr = arr.transpose(2, 0, 1)
        elif arr.shape[0] in (1, 3):
            pass
        else:
            raise ValueError(f"Cannot identify channel dim for shape {arr.shape}")
    else:
        raise ValueError(f"Expected 2D/3D image, got {arr.shape}")
    return arr.astype(np.float32)


def load_image_chw(path, clip_gt=False):
    arr = image_to_chw(load_npy(path))
    if clip_gt:
        arr = np.clip(arr, 0.0, 1.0)
    return arr


def _robust_scale_stats(arr, low_pct=1.0, high_pct=99.0):
    """1st/99th percentile range -- robust to outliers, never discards info the way a
    hard [0,1] clip would."""
    lo = float(np.percentile(arr, low_pct))
    hi = float(np.percentile(arr, high_pct))
    if hi - lo < 1e-6:
        hi = lo + 1e-6
    return lo, hi


def cv2_classical_prior(img_chw, d=5, sigma_color=0.08, sigma_space=5):
    """Bilateral-filtered classical prior, per channel, using a robust percentile
    rescale (not a hard clip) so out-of-[0,1] input values are preserved."""
    c = img_chw.shape[0]
    out = np.zeros_like(img_chw, dtype=np.float32)
    for i in range(c):
        ch = img_chw[i].astype(np.float32)
        lo, hi = _robust_scale_stats(ch)
        scaled = (ch - lo) / (hi - lo)
        filtered = cv2.bilateralFilter(np.ascontiguousarray(scaled), d, sigma_color, sigma_space)
        out[i] = filtered * (hi - lo) + lo
    return out


def add_cv2_prior_channels(n_patch_np):
    """n_patch_np: numpy (C,H,W). Returns numpy (2C,H,W) = [raw, classical_prior]."""
    prior = cv2_classical_prior(n_patch_np)
    return np.concatenate([n_patch_np, prior], axis=0).astype(np.float32)


def classical_restore_np(noisy_chw):
    """OpenCV-only reference baseline: fastNlMeansDenoising + bicubic 2x upsample.
    Not used at inference by run.py, kept here for parity with training-time
    validation / sanity checks."""
    c, h, w = noisy_chw.shape
    denoised = np.zeros_like(noisy_chw, dtype=np.float32)
    for i in range(c):
        ch = noisy_chw[i].astype(np.float32)
        lo, hi = _robust_scale_stats(ch)
        scaled = np.clip((ch - lo) / (hi - lo), 0.0, 1.0)
        u8 = (scaled * 255).astype(np.uint8)
        d = cv2.fastNlMeansDenoising(u8, None, h=7, templateWindowSize=7, searchWindowSize=21)
        denoised[i] = (d.astype(np.float32) / 255.0) * (hi - lo) + lo
    up = np.zeros((c, h * 2, w * 2), dtype=np.float32)
    for i in range(c):
        up[i] = cv2.resize(denoised[i], (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    return np.clip(up, 0.0, 1.0)
