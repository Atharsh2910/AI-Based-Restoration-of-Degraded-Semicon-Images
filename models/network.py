"""
Hierarchical NAFNet U-Net + Restormer-style bottleneck transformer + unrolled
data-consistency refinement, for 2x super-resolution / denoising of grayscale
(H, W) -> (2H, 2W) images.

This module contains ONLY the model definition, so it can be imported by both
train.py (to build + train the network) and run.py (to build + load weights
for inference) without pulling in any training-only dependencies.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class LayerNorm2d(nn.Module):
    def __init__(self, ch, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ch))
        self.bias = nn.Parameter(torch.zeros(ch))
        self.eps = eps

    def forward(self, x):
        # Compute the normalization statistics in fp32 regardless of the surrounding
        # autocast context -- variance is numerically fragile (under/overflow) in
        # reduced precision and is a common source of NaN under fp16 autocast.
        orig_dtype = x.dtype
        x32 = x.float()
        mu = x32.mean(1, keepdim=True)
        var = x32.var(1, keepdim=True, unbiased=False)
        x32 = (x32 - mu) / torch.sqrt(var + self.eps)
        x32 = x32 * self.weight.float().view(1, -1, 1, 1) + self.bias.float().view(1, -1, 1, 1)
        return x32.to(orig_dtype)


class DropPath(nn.Module):
    def __init__(self, target_prob=0.0):
        super().__init__()
        self.target_prob = target_prob
        self.drop_prob = 0.0

    def forward(self, x):
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.rand(shape, dtype=x.dtype, device=x.device).add_(keep_prob).floor_()
        return x.div(keep_prob) * mask


class NAFBlock(nn.Module):
    def __init__(self, ch, dw_expand=2, ffn_expand=2, drop_path=0.0, use_dilated=False):
        super().__init__()
        dw_ch = ch * dw_expand
        self.norm1 = LayerNorm2d(ch)
        self.conv1 = nn.Conv2d(ch, dw_ch, 1)
        self.dwconv = nn.Conv2d(dw_ch, dw_ch, 3, padding=1, groups=dw_ch)
        self.use_dilated = use_dilated
        if use_dilated:
            self.dwconv_dilated = nn.Conv2d(dw_ch, dw_ch, 3, padding=2, dilation=2, groups=dw_ch)
        self.sg1 = SimpleGate()
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw_ch // 2, dw_ch // 2, 1))
        self.conv2 = nn.Conv2d(dw_ch // 2, ch, 1)
        self.beta = nn.Parameter(torch.zeros(1, ch, 1, 1))

        ffn_ch = ch * ffn_expand
        self.norm2 = LayerNorm2d(ch)
        self.conv3 = nn.Conv2d(ch, ffn_ch, 1)
        self.sg2 = SimpleGate()
        self.conv4 = nn.Conv2d(ffn_ch // 2, ch, 1)
        self.gamma = nn.Parameter(torch.zeros(1, ch, 1, 1))

        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        y = self.norm1(x)
        y = self.conv1(y)
        y_local = self.dwconv(y)
        y = y_local + self.dwconv_dilated(y) if self.use_dilated else y_local
        y = self.sg1(y)
        y = y * self.sca(y)
        y = self.conv2(y)
        x = x + self.drop_path(y * self.beta)

        y = self.norm2(x)
        y = self.conv3(y)
        y = self.sg2(y)
        y = self.conv4(y)
        x = x + self.drop_path(y * self.gamma)
        return x


class MDTA(nn.Module):
    """Multi-Dconv Head Transposed Attention (Restormer-style): self-attention computed
    over CHANNELS rather than pixels, so cost is linear in spatial size."""
    def __init__(self, ch, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.qkv_dw = nn.Conv2d(ch * 3, ch * 3, 3, padding=1, groups=ch * 3)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dw(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        head_c = c // self.num_heads
        q = q.reshape(b, self.num_heads, head_c, h * w)
        k = k.reshape(b, self.num_heads, head_c, h * w)
        v = v.reshape(b, self.num_heads, head_c, h * w)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = (attn @ v).reshape(b, c, h, w)
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, ch, num_heads=4, ffn_expand=2):
        super().__init__()
        self.norm1 = LayerNorm2d(ch)
        self.attn = MDTA(ch, num_heads=num_heads)
        self.norm2 = LayerNorm2d(ch)
        ffn_ch = ch * ffn_expand
        self.ffn1 = nn.Conv2d(ch, ffn_ch, 1)
        self.ffn_dw = nn.Conv2d(ffn_ch, ffn_ch, 3, padding=1, groups=ffn_ch)
        self.sg = SimpleGate()
        self.ffn2 = nn.Conv2d(ffn_ch // 2, ch, 1)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        y = self.norm2(x)
        y = self.ffn_dw(self.ffn1(y))
        y = self.sg(y)
        y = self.ffn2(y)
        return x + y


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch * 2, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class UpsamplePS(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        out_ch = in_ch // 2
        self.conv = nn.Conv2d(in_ch, out_ch * 4, 3, padding=1)
        self.ps = nn.PixelShuffle(2)

    def forward(self, x):
        return self.ps(self.conv(x))


class SkipFuse(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.fuse = nn.Conv2d(ch * 2, ch, 1)

    def forward(self, up, skip):
        return self.fuse(torch.cat([up, skip], dim=1))


class UnrolledStage(nn.Module):
    """Data-consistency pull toward the fixed post-U-Net feature map (feat0),
    followed by a NAFNet prior."""
    def __init__(self, ch, n_naf=2, drop_path=0.0, use_dilated=False):
        super().__init__()
        self.data_proj = nn.Conv2d(ch, ch, 3, padding=1)
        self.eta = nn.Parameter(torch.tensor(0.1))
        self.prior = nn.Sequential(
            *[NAFBlock(ch, drop_path=drop_path, use_dilated=use_dilated) for _ in range(n_naf)]
        )

    def forward(self, feat, feat0):
        feat = feat - self.eta * (self.data_proj(feat) - feat0)
        return self.prior(feat)


class PixelShuffleUpHead(nn.Module):
    def __init__(self, ch, out_ch):
        super().__init__()
        self.pre = nn.Conv2d(ch, ch * 4, 3, padding=1)
        self.shuffle = nn.PixelShuffle(2)
        self.refine = NAFBlock(ch)
        self.proj = nn.Conv2d(ch, out_ch, 3, padding=1)

    def forward(self, x):
        x = self.shuffle(self.pre(x))
        x = self.refine(x)
        return self.proj(x)


class HybridUNetTransformerUnfold(nn.Module):
    def __init__(self, raw_ch=1, use_prior=True, base_ch=48,
                 enc_blocks=(2, 2, 4), dec_blocks=(2, 2, 2),
                 bottleneck_naf=2, bottleneck_attn=2, transformer_heads=4,
                 n_unroll_stages=2, naf_per_unroll=2,
                 deep_supervision=True, max_drop_path=0.1, use_grad_checkpoint=False):
        super().__init__()
        self.raw_ch = raw_ch
        self.use_prior = use_prior
        self.deep_supervision = deep_supervision
        self.use_grad_checkpoint = use_grad_checkpoint
        in_ch = raw_ch * (2 if use_prior else 1)
        out_ch = raw_ch
        n_levels = len(enc_blocks)
        self.down_multiple = 2 ** n_levels

        self.head = nn.Conv2d(in_ch, base_ch, 3, padding=1)

        self.enc_stages = nn.ModuleList()
        self.downs = nn.ModuleList()
        ch = base_ch
        for n_blocks in enc_blocks:
            self.enc_stages.append(nn.Sequential(*[NAFBlock(ch) for _ in range(n_blocks)]))
            self.downs.append(Downsample(ch))
            ch *= 2

        self.bottleneck = nn.Sequential(
            *[NAFBlock(ch) for _ in range(bottleneck_naf)],
            *[TransformerBlock(ch, num_heads=transformer_heads) for _ in range(bottleneck_attn)],
        )

        self.ups = nn.ModuleList()
        self.skip_fuses = nn.ModuleList()
        self.dec_stages = nn.ModuleList()
        for n_blocks in reversed(dec_blocks):
            self.ups.append(UpsamplePS(ch))
            ch //= 2
            self.skip_fuses.append(SkipFuse(ch))
            self.dec_stages.append(nn.Sequential(*[NAFBlock(ch) for _ in range(n_blocks)]))
        assert ch == base_ch, f"decoder channel mismatch: ended at {ch}, expected {base_ch}"

        dp_rates = [max_drop_path * i / max(1, n_unroll_stages - 1) for i in range(n_unroll_stages)]
        self.unroll_stages = nn.ModuleList([
            UnrolledStage(base_ch, naf_per_unroll, drop_path=dp_rates[i],
                          use_dilated=(i == n_unroll_stages - 1))
            for i in range(n_unroll_stages)
        ])

        self.up_head = PixelShuffleUpHead(base_ch, out_ch)
        self.aux_heads = nn.ModuleList([
            PixelShuffleUpHead(base_ch, out_ch) for _ in range(max(0, n_unroll_stages - 1))
        ]) if deep_supervision else nn.ModuleList()

    def _cp(self, module, *args):
        if self.use_grad_checkpoint and self.training:
            return torch.utils.checkpoint.checkpoint(module, *args, use_reentrant=False)
        return module(*args)

    def _pad_to_multiple(self, x):
        h, w = x.shape[-2:]
        m = self.down_multiple
        pad_h = (m - h % m) % m
        pad_w = (m - w % m) % m
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return x, pad_h, pad_w

    def forward(self, x, return_aux=False):
        raw = x[:, :self.raw_ch]
        bicubic = F.interpolate(raw, scale_factor=2, mode="bicubic", align_corners=False)
        orig_h, orig_w = x.shape[-2:]

        x_pad, pad_h, pad_w = self._pad_to_multiple(x)
        feat = self.head(x_pad)

        skips = []
        for enc, down in zip(self.enc_stages, self.downs):
            feat = self._cp(enc, feat)
            skips.append(feat)
            feat = down(feat)

        feat = self._cp(self.bottleneck, feat)

        for up, fuse, dec, skip in zip(self.ups, self.skip_fuses, self.dec_stages, reversed(skips)):
            feat = up(feat)
            feat = fuse(feat, skip)
            feat = self._cp(dec, feat)

        if pad_h or pad_w:
            feat = feat[:, :, :orig_h, :orig_w]

        feat0 = feat
        aux_outputs = []
        for i, stage in enumerate(self.unroll_stages):
            feat = self._cp(stage, feat, feat0)
            if self.deep_supervision and return_aux and i < len(self.unroll_stages) - 1:
                aux_outputs.append(bicubic + self.aux_heads[i](feat))

        out = bicubic + self.up_head(feat)
        return (out, aux_outputs) if return_aux else out


DEFAULT_MODEL_CONFIG = {
    "IN_CH": 1,
    "USE_CV2_PRIOR": True,
    "BASE_CH": 48,
    "ENC_BLOCKS": [2, 2, 4],
    "DEC_BLOCKS": [2, 2, 2],
    "BOTTLENECK_NAF": 2,
    "BOTTLENECK_ATTN": 2,
    "TRANSFORMER_HEADS": 4,
    "N_UNROLL_STAGES": 2,
    "NAF_PER_UNROLL": 2,
    "DEEP_SUPERVISION": True,
    "MAX_DROP_PATH": 0.1,
    "USE_GRAD_CHECKPOINT": True,
    # inference-time settings (auto-selected by train.py based on validation)
    "USE_TTA": True,
    "USE_IBP_REFINE": True,
    "IBP_ITERS": 2,
    "IBP_ALPHA": 0.10,
    "TILE_SIZE": 256,
    "TILE_OVERLAP": 32,
}


def build_model(cfg, device="cpu", use_grad_checkpoint=None):
    """Build the network from a config dict (see DEFAULT_MODEL_CONFIG for keys)."""
    ugc = cfg["USE_GRAD_CHECKPOINT"] if use_grad_checkpoint is None else use_grad_checkpoint
    model = HybridUNetTransformerUnfold(
        raw_ch=cfg["IN_CH"], use_prior=cfg["USE_CV2_PRIOR"], base_ch=cfg["BASE_CH"],
        enc_blocks=tuple(cfg["ENC_BLOCKS"]), dec_blocks=tuple(cfg["DEC_BLOCKS"]),
        bottleneck_naf=cfg["BOTTLENECK_NAF"], bottleneck_attn=cfg["BOTTLENECK_ATTN"],
        transformer_heads=cfg["TRANSFORMER_HEADS"],
        n_unroll_stages=cfg["N_UNROLL_STAGES"], naf_per_unroll=cfg["NAF_PER_UNROLL"],
        deep_supervision=cfg["DEEP_SUPERVISION"], max_drop_path=cfg["MAX_DROP_PATH"],
        use_grad_checkpoint=ugc,
    )
    return model.to(device)
