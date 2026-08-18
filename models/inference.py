"""
Test-time inference helpers: 8-way geometric TTA, Iterative Back-Projection (IBP)
refinement, and tiled (chop-and-stitch) inference for large images.
Pure torch/OpenCV -- no internet access required.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .preprocessing import cv2_classical_prior


@torch.no_grad()
def tta_predict(eval_model, x):
    """8-way geometric test-time augmentation (flips + 90-degree rotations)."""
    preds = []
    transforms = [
        (lambda t: t,                                lambda t: t),
        (lambda t: torch.flip(t, [-1]),               lambda t: torch.flip(t, [-1])),
        (lambda t: torch.flip(t, [-2]),               lambda t: torch.flip(t, [-2])),
        (lambda t: torch.flip(t, [-1, -2]),           lambda t: torch.flip(t, [-1, -2])),
        (lambda t: torch.rot90(t, 1, [-2, -1]),       lambda t: torch.rot90(t, -1, [-2, -1])),
        (lambda t: torch.rot90(t, 2, [-2, -1]),       lambda t: torch.rot90(t, -2, [-2, -1])),
        (lambda t: torch.rot90(t, 3, [-2, -1]),       lambda t: torch.rot90(t, -3, [-2, -1])),
        (lambda t: torch.flip(torch.rot90(t, 1, [-2, -1]), [-1]),
         lambda t: torch.rot90(torch.flip(t, [-1]), -1, [-2, -1])),
    ]
    for fwd, inv in transforms:
        out = eval_model(fwd(x), return_aux=False)
        preds.append(inv(out.float()))
    return torch.stack(preds, dim=0).mean(dim=0)


@torch.no_grad()
def ibp_refine(pred, consistency_target, iters=2, alpha=0.10):
    """Classical iterative back-projection against a denoised consistency target
    (the classical prior), pulling the HR estimate toward structural consistency
    without re-injecting noise."""
    out = pred.clone()
    for _ in range(iters):
        down = F.avg_pool2d(torch.clamp(out, 0.0, 1.0), kernel_size=2)
        error_up = F.interpolate(consistency_target - down, scale_factor=2, mode="bicubic", align_corners=False)
        out = out + alpha * error_up
    return torch.clamp(out, 0.0, 1.0)


@torch.no_grad()
def enhanced_predict(eval_model, x, raw_ch=1, use_prior=True, use_tta=True, use_ibp=True,
                      ibp_iters=2, ibp_alpha=0.10):
    pred = tta_predict(eval_model, x) if use_tta else eval_model(x, return_aux=False)
    if use_ibp:
        if use_prior and x.shape[1] >= raw_ch * 2:
            consistency_target = x[:, raw_ch:raw_ch * 2]
        else:
            raw_np = x[:, :raw_ch].detach().cpu().numpy()
            prior_np = np.stack([cv2_classical_prior(im) for im in raw_np], axis=0)
            consistency_target = torch.from_numpy(prior_np).to(x.device)
        pred = ibp_refine(pred, consistency_target, iters=ibp_iters, alpha=ibp_alpha)
    return torch.clamp(pred, 0.0, 1.0)


@torch.no_grad()
def tiled_predict(eval_model, x, raw_ch=1, use_prior=True, tile=256, overlap=32,
                   use_tta=False, use_ibp=False, ibp_iters=2, ibp_alpha=0.10):
    """Chop-and-stitch inference with overlap blending -- bounds memory use for
    large images. Falls back to a single full-image pass when the image already
    fits within one tile."""
    _, c_in, h, w = x.shape
    if h <= tile and w <= tile:
        return enhanced_predict(eval_model, x, raw_ch=raw_ch, use_prior=use_prior,
                                 use_tta=use_tta, use_ibp=use_ibp,
                                 ibp_iters=ibp_iters, ibp_alpha=ibp_alpha)
    scale = 2
    out = torch.zeros(x.shape[0], raw_ch, h * scale, w * scale, device=x.device)
    weight = torch.zeros_like(out)
    stride = max(1, tile - overlap)
    tops = list(range(0, max(1, h - tile + 1), stride)) or [0]
    lefts = list(range(0, max(1, w - tile + 1), stride)) or [0]
    if tops[-1] + tile < h:
        tops.append(h - tile)
    if lefts[-1] + tile < w:
        lefts.append(w - tile)
    for top in tops:
        for left in lefts:
            bottom, right = min(top + tile, h), min(left + tile, w)
            top0, left0 = max(0, bottom - tile), max(0, right - tile)
            patch = x[:, :, top0:bottom, left0:right]
            pred_patch = enhanced_predict(eval_model, patch, raw_ch=raw_ch, use_prior=use_prior,
                                           use_tta=use_tta, use_ibp=use_ibp,
                                           ibp_iters=ibp_iters, ibp_alpha=ibp_alpha)
            pt, pl, pb, pr = top0 * scale, left0 * scale, bottom * scale, right * scale
            out[:, :, pt:pb, pl:pr] += pred_patch
            weight[:, :, pt:pb, pl:pr] += 1.0
    return torch.clamp(out / weight.clamp(min=1e-6), 0.0, 1.0)
