"""Hierarchical UMamba: residual encoder, Mamba bottleneck and a decoder with five output heads.

Builds on U-Mamba (Ma, Li and Wang, 2024; Apache-2.0, https://github.com/bowang-lab/U-Mamba) and the residual encoder-decoder blocks of nnU-Net /
dynamic-network-architectures (DKFZ; Apache-2.0). See NOTICE.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

FILTERS = (32, 64, 128, 256, 256, 256)
HEADS = (("l0", 3), ("l1", 6), ("l2", 32), ("l3", 134), ("pathology", 2))
PATCH = (160, 160, 160)
NORM = {"eps": 1e-5, "affine": True}


class ConvNormAct(nn.Module):
    def __init__(self, ch, act=True):
        super().__init__()
        self.conv = nn.Conv3d(ch, ch, 3, 1, 1, bias=True)
        self.norm = nn.InstanceNorm3d(ch, **NORM)
        ops = [self.conv, self.norm]
        if act:
            self.nonlin = nn.LeakyReLU(inplace=True)
            ops.append(self.nonlin)
        self.all_modules = nn.Sequential(*ops)

    def forward(self, x):
        return self.all_modules(x)


class BasicBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = ConvNormAct(ch)
        self.conv2 = ConvNormAct(ch, act=False)
        self.nonlin2 = nn.LeakyReLU(inplace=True)

    def forward(self, x):
        out = self.conv2(self.conv1(x))
        out += x
        return self.nonlin2(out)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(cin, cout, 3, stride, 1)
        self.norm1 = nn.InstanceNorm3d(cout, **NORM)
        self.conv2 = nn.Conv3d(cout, cout, 3, 1, 1)
        self.norm2 = nn.InstanceNorm3d(cout, **NORM)
        self.conv3 = nn.Conv3d(cin, cout, 1, stride)
        self.act1 = nn.LeakyReLU(inplace=True)
        self.act2 = nn.LeakyReLU(inplace=True)

    def forward(self, x):
        y = self.norm2(self.conv2(self.act1(self.norm1(self.conv1(x)))))
        return self.act2(y + self.conv3(x))


def stage(cin, cout, stride):
    return nn.Sequential(ResBlock(cin, cout, stride), BasicBlock(cout))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = stage(1, FILTERS[0], 1)
        strides = (1, 2, 2, 2, 2, 2)
        chans = (FILTERS[0],) + FILTERS[:-1]
        self.stages = nn.ModuleList([stage(i, o, s) for i, o, s in zip(chans, FILTERS, strides)])

    def forward(self, x):
        x = self.stem(x)
        skips = []
        for s in self.stages:
            x = s(x)
            skips.append(x)
        return skips


class Upsample(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv3d(cin, cout, 1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.upsample_layers = nn.ModuleList()
        self.stages = nn.ModuleList()
        for i in range(1, len(FILTERS)):
            below, skip = FILTERS[-i], FILTERS[-(i + 1)]
            self.upsample_layers.append(Upsample(below, skip))
            self.stages.append(nn.Sequential(ResBlock(2 * skip, skip), BasicBlock(skip)))
        for name, n in HEADS:
            setattr(self, "seg_head_" + name, nn.Conv3d(FILTERS[0], n, 1, 1, 0, bias=True))

    def forward(self, skips):
        x = skips[-1]
        for i, (up, st) in enumerate(zip(self.upsample_layers, self.stages)):
            x = st(torch.cat((up(x), skips[-(i + 2)]), dim=1))
        return tuple(getattr(self, "seg_head_" + name)(x) for name, _ in HEADS)


def selective_scan(u, delta, A, B, C, D, z, delta_bias):
    """Reference selective scan (as in mamba-ssm)."""
    dtype = u.dtype
    u = u.float()
    delta = F.softplus(delta.float() + delta_bias[..., None].float())
    x = A.new_zeros((u.shape[0], A.shape[0], A.shape[1]))
    delta_a = torch.exp(torch.einsum("bdl,dn->bdln", delta, A))
    delta_b_u = torch.einsum("bdl,bnl,bdl->bdln", delta, B.float(), u)
    ys = []
    for i in range(u.shape[2]):
        x = delta_a[:, :, i] * x + delta_b_u[:, :, i]
        ys.append(torch.einsum("bdn,bn->bd", x, C.float()[:, :, i]))
    out = torch.stack(ys, dim=2) + u * D[:, None]
    return (out * F.silu(z)).to(dtype)


class Mamba(nn.Module):
    """Mamba-1 block in PyTorch with the parameter names of mamba_ssm.Mamba (Apache-2.0, Gu and Dao)."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_state = d_state
        d_inner = expand * d_model
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv1d = nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner, padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)
        self.A_log = nn.Parameter(torch.zeros(d_inner, d_state))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

    def forward(self, h):
        b, n, d = h.shape
        xz = (self.in_proj.weight @ h.permute(2, 0, 1).reshape(d, b * n)).reshape(-1, b, n).permute(1, 0, 2)
        x, z = xz.chunk(2, dim=1)
        x = F.silu(self.conv1d(x)[..., :n])
        dt, B, C = torch.split(self.x_proj(x.permute(0, 2, 1).reshape(b * n, -1)), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = (self.dt_proj.weight @ dt.t()).reshape(-1, b, n).permute(1, 0, 2)
        B = B.reshape(b, n, -1).permute(0, 2, 1).contiguous()
        C = C.reshape(b, n, -1).permute(0, 2, 1).contiguous()
        y = selective_scan(x, dt, -torch.exp(self.A_log.float()), B, C, self.D.float(), z, self.dt_proj.bias.float())
        return self.out_proj(y.permute(0, 2, 1))


class MambaLayer(nn.Module):
    def __init__(self, dim, fast):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        if fast:
            from mamba_ssm import Mamba as FastMamba
            self.mamba = FastMamba(d_model=dim, d_state=16, d_conv=4, expand=2)
        else:
            self.mamba = Mamba(dim)

    def forward(self, x):
        x = x.float()
        return self.mamba(self.norm(x.flatten(2))).reshape(x.shape)


class HierUMamba(nn.Module):
    """Returns the logits of the L0, L1, L2, L3 and pathology heads."""

    def __init__(self, fast_mamba=False):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.mamba_layer = MambaLayer((PATCH[0] // 32) ** 3, fast_mamba)

    def forward(self, x):
        skips = self.encoder(x)
        skips[-1] = self.mamba_layer(skips[-1])
        return self.decoder(skips)
