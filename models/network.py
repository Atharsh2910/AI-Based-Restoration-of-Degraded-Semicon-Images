"""NAFNet encoder-decoder with a Restormer MDTA bottleneck and 2x SR head."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, ch, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, ch, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, ch, 1, 1))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        mu = xf.mean(1, keepdim=True)
        var = (xf - mu).pow(2).mean(1, keepdim=True)
        y = (xf - mu) * torch.rsqrt(var + self.eps)
        return (y * self.weight + self.bias).to(x.dtype)


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty(x.shape[0], 1, 1, 1).bernoulli_(keep) / keep
        return x * mask


class NAFBlock(nn.Module):
    def __init__(self, c, dw_expand=2, ffn_expand=2, drop_path=0.0):
        super().__init__()
        dw, ffn = c * dw_expand, c * ffn_expand
        self.norm1 = LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dw, 1)
        self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw // 2, dw // 2, 1))
        self.conv3 = nn.Conv2d(dw // 2, c, 1)
        self.norm2 = LayerNorm2d(c)
        self.conv4 = nn.Conv2d(c, ffn, 1)
        self.conv5 = nn.Conv2d(ffn // 2, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.dp = DropPath(drop_path)

    def forward(self, x):
        y = self.conv2(self.conv1(self.norm1(x)))
        a, b = y.chunk(2, dim=1)
        gated = a * b
        y = self.conv3(gated * self.sca(gated))
        x = x + self.dp(y) * self.beta
        y = self.conv4(self.norm2(x))
        a, b = y.chunk(2, dim=1)
        return x + self.dp(self.conv5(a * b)) * self.gamma


class MDTA(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        assert dim % heads == 0, f"dim {dim} not divisible by heads {heads}"
        self.heads = heads
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv_dw(self.qkv(x)).chunk(3, dim=1)
        q, k, v = (t.reshape(b, self.heads, c // self.heads, h * w) for t in (q, k, v))
        q = F.normalize(q.float(), dim=-1)
        k = F.normalize(k.float(), dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature.float()
        attn = attn.softmax(dim=-1).to(v.dtype)
        return self.proj((attn @ v).reshape(b, c, h, w))


class GDFN(nn.Module):
    def __init__(self, dim, ffn_factor=2.66):
        super().__init__()
        hid = int(dim * ffn_factor)
        self.project_in = nn.Conv2d(dim, hid * 2, 1, bias=False)
        self.dwconv = nn.Conv2d(hid * 2, hid * 2, 3, padding=1, groups=hid * 2, bias=False)
        self.project_out = nn.Conv2d(hid, dim, 1, bias=False)

    def forward(self, x):
        a, b = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(a) * b)


class RestormerBlock(nn.Module):
    def __init__(self, dim, heads, ffn_factor, drop_path=0.0):
        super().__init__()
        self.n1, self.attn = LayerNorm2d(dim), MDTA(dim, heads)
        self.n2, self.ffn = LayerNorm2d(dim), GDFN(dim, ffn_factor)
        self.dp = DropPath(drop_path)

    def forward(self, x):
        x = x + self.dp(self.attn(self.n1(x)))
        return x + self.dp(self.ffn(self.n2(x)))


class PixelShuffleUp(nn.Module):
    def __init__(self, cin, cout, scale=2):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout * scale * scale, 1, bias=False)
        self.shuffle = nn.PixelShuffle(scale)

    def forward(self, x):
        return self.shuffle(self.conv(x))


class MDTAUpsample(nn.Module):
    def __init__(self, ch, heads, ffn_factor, n_attn, n_naf, dpr, scale=2):
        super().__init__()
        self.expand = nn.Conv2d(ch, ch * scale * scale, 3, padding=1)
        self.shuffle = nn.PixelShuffle(scale)
        self.attn = nn.Sequential(*[
            RestormerBlock(ch, heads, ffn_factor, dpr[i]) for i in range(n_attn)
        ])
        self.naf = nn.Sequential(*[
            NAFBlock(ch, drop_path=dpr[n_attn + i]) for i in range(n_naf)
        ])

    def forward(self, x):
        return self.naf(self.attn(self.shuffle(self.expand(x))))


class NAFRestormer(nn.Module):
    PAD_LEVELS = 3

    def __init__(self, cfg):
        super().__init__()
        c = cfg["BASE_CH"]
        enc_n, dec_n = cfg["ENC_BLOCKS"], cfg["DEC_BLOCKS"]
        levels = len(enc_n)
        assert len(dec_n) == levels
        self.scale = cfg["SCALE"]
        channels = [c * 2 ** i for i in range(levels + 1)]
        heads, ffn = cfg["HEADS"], cfg["FFN_FACTOR"]

        total = (sum(enc_n) + cfg["BOTTLENECK_NAF"] + cfg["BOTTLENECK_ATTN"] +
                 sum(dec_n) + cfg["UP_ATTN_BLOCKS"] + cfg["UP_NAF_BLOCKS"])
        dpr = iter(torch.linspace(0, cfg["MAX_DROP_PATH"], total).tolist())
        take = lambda n: [next(dpr) for _ in range(n)]

        self.intro = nn.Conv2d(1, c, 3, padding=1)
        self.enc = nn.ModuleList([
            nn.Sequential(*[NAFBlock(channels[i], drop_path=d)
                            for d in take(enc_n[i])]) for i in range(levels)
        ])
        self.down = nn.ModuleList([
            nn.Conv2d(channels[i], channels[i + 1], 2, stride=2) for i in range(levels)
        ])
        self.mid_naf = nn.Sequential(*[
            NAFBlock(channels[levels], drop_path=d)
            for d in take(cfg["BOTTLENECK_NAF"])
        ])
        self.mid_attn = nn.Sequential(*[
            RestormerBlock(channels[levels], heads, ffn, d)
            for d in take(cfg["BOTTLENECK_ATTN"])
        ])
        self.up = nn.ModuleList([
            PixelShuffleUp(channels[i + 1], channels[i]) for i in range(levels)
        ])
        self.dec = nn.ModuleList([
            nn.Sequential(*[NAFBlock(channels[i], drop_path=d)
                            for d in take(dec_n[i])]) for i in range(levels)
        ])
        up_count = cfg["UP_ATTN_BLOCKS"] + cfg["UP_NAF_BLOCKS"]
        self.sr = MDTAUpsample(
            c, heads, ffn, cfg["UP_ATTN_BLOCKS"], cfg["UP_NAF_BLOCKS"],
            take(up_count), self.scale,
        )
        self.out = nn.Conv2d(c, 1, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, return_aux=False):
        x = x[:, :1]
        h, w = x.shape[-2:]
        multiple = 2 ** len(self.enc)
        ph, pw = (-h) % multiple, (-w) % multiple
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x

        f = self.intro(xp - 0.5)
        skips = []
        for enc, down in zip(self.enc, self.down):
            f = enc(f)
            skips.append(f)
            f = down(f)
        f = self.mid_attn(self.mid_naf(f))
        for i in reversed(range(len(self.enc))):
            f = self.dec[i](self.up[i](f) + skips[i])
        f = self.sr(f)

        base = F.interpolate(xp.clamp(0, 1), scale_factor=self.scale,
                             mode="bicubic", align_corners=False)
        out = self.out(f) + base
        out = out[..., :h * self.scale, :w * self.scale]
        return (out, []) if return_aux else out


DEFAULT_MODEL_CONFIG = {
    "IN_CH": 1,
    "SCALE": 2,
    "USE_CV2_PRIOR": False,
    "BASE_CH": 48,
    "ENC_BLOCKS": [2, 2, 4],
    "DEC_BLOCKS": [2, 2, 2],
    "BOTTLENECK_NAF": 2,
    "BOTTLENECK_ATTN": 2,
    "HEADS": 4,
    "FFN_FACTOR": 2.66,
    "UP_ATTN_BLOCKS": 1,
    "UP_NAF_BLOCKS": 1,
    "MAX_DROP_PATH": 0.1,
    "DEEP_SUPERVISION": True,
    "USE_GRAD_CHECKPOINT": False,
    "USE_TTA": True,
    "USE_IBP_REFINE": False,
    "IBP_ITERS": 2,
    "IBP_ALPHA": 0.10,
    "TILE_SIZE": 256,
    "TILE_OVERLAP": 32,
}


def build_model(cfg, device="cpu", use_grad_checkpoint=None):
    return NAFRestormer(cfg).to(device)


def count_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6
