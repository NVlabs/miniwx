# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
uv run python records/15min/train.py
uv run torchrun --standalone --nproc_per_node=8 records/15min/train.py
"""

import argparse
import copy
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import cache
from itertools import batched, chain
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
import wandb
from dion import NorMuon
from torch import nn
from torch.amp import autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import LambdaLR

sys.path.append(str(Path(__file__).parents[2]))
import utils.dist
from dataset import (
    ERA5,
    HUMIDITY,
    PRESSURE_LEVELS,
    VARIABLES,
    ERA5Rollout,
    calculate_latitude_weights,
    load_stats,
    setup_dataloader,
)
from utils.dist import is_main_process, print0, setup_distributed, setup_torch
from utils.eval import evaluate, report, rollout_metrics

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    a = p.add_argument
    # fmt: off
    # run
    a("--experiment",    type=str,   default="default")           # experiments/<experiment>
    a("--seed",          type=int,   default=42)                  # base seed (rank is added)
    a("--wandb",         action="store_true")                     # log to wandb
    # data
    a("--batch-size",    type=int,   default=64)                  # global = ranks * ics per rank * ensembles
    a("--ensembles",     type=int,   default=2)                   # ensemble members per initial condition
    a("--gas",           type=int,   default=1)                   # gradient accumulation steps
    # schedule
    a("--steps",         type=int,   default=11200)               # total training steps (~855s on 8xH100)
    a("--warmup",        type=int,   default=50)                  # linear LR warmup steps
    a("--decay",         type=float, default=0.4)                 # 1-sqrt LR cooldown, fraction of --steps (0 = none)
    a("--rollout",       type=float, default=0.2)                 # 2-step rollout of 2 of every 3 noisy ics, fraction of --steps
    a("--grad-norm",     type=float, default=float("inf"))        # grad clipping norm (inf = disabled)
    a("--synoptic-weight", type=float, default=0.20)              # weight on 4x-pooled synoptic Energy Score
    a("--ema-decay",     type=float, default=0.995)               # cooldown EMA decay (0 = disabled)
    # eval
    a("--val-every",     type=int,   default=3000)                # validate every N steps (-1 = last step only)
    a("--val-ensemble",  type=int,   default=8)                   # ensemble members for validation
    # adamw
    a("--adam-lr",       type=float, default=1e-3)                # adamw learning rate
    a("--adam-wd",       type=float, default=0.0)                 # adamw weight decay
    a("--adam-betas",    type=float, nargs=2, default=(0.9, 0.95))# adamw betas (beta1, beta2)
    a("--adam-eps",      type=float, default=1e-10)               # adamw denominator epsilon
    # muon
    a("--muon-lr",       type=float, default=0.01)                # muon learning rate
    a("--muon-wd",       type=float, default=0.10)                # muon weight decay
    a("--muon-beta2",    type=float, default=0.95)                # second-moment decay for variance reduction
    a("--muon-momentum", type=float, default=0.95)                # Nesterov momentum
    # fmt: on
    return p.parse_args()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


# Spatial noise added to the tokens ahead of the first block: white noise on
# token grids pooled by these factors, resized to the full grid
NOISE = (8, 4, 2)


@dataclass
class ModelConfig:
    input_size: tuple[int, int]
    in_channels: int
    out_channels: int
    depth: int = 8
    aspect_ratio: int = 128
    head_dim: int = 64
    mlp_ratio: int = 3
    patch_size: int = 2
    noise_dim: int = 32
    level_channels: int = 8
    pit_gate_ratio: float = 1.25
    pit_start_block: int = 1

    def __post_init__(self) -> None:
        assert self.input_size[0] % self.patch_size == 0
        assert self.input_size[1] % self.patch_size == 0
        assert math.isqrt(self.head_dim) ** 2 == self.head_dim

    @property
    def grid_size(self) -> tuple[int, int]:
        return (
            self.input_size[0] // self.patch_size,
            self.input_size[1] // self.patch_size,
        )

    @property
    def hidden_dim(self) -> int:
        h = self.head_dim
        return (self.depth * self.aspect_ratio + h - 1) // h * h

    @property
    def num_heads(self) -> int:
        return self.hidden_dim // self.head_dim

    @property
    def mlp_hidden_dim(self) -> int:
        return self.mlp_ratio * self.hidden_dim


def norm(x, eps: float | None = None) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=eps)


def modulate(x, shift, scale) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class RoPE(nn.Module):
    """SO(3)-RoPE for Spherical Transformers (arxiv.org/abs/2610.06229)"""

    @staticmethod
    def generators(l: int) -> list[torch.Tensor]:
        m = torch.arange(-l, l + 1, dtype=torch.float64)
        up = torch.diag((l * (l + 1) - m[:-1] * (m[:-1] + 1)).sqrt(), -1)
        s = (-1.0) ** m
        q = torch.diag(torch.where(m > 0, 1, torch.where(m < 0, -1j * s, 2**0.5)))
        q = (
            q + torch.diag(torch.where(m < 0, s, torch.where(m > 0, 1j, 0))).flip(1)
        ) / 2**0.5
        return [
            (q.mH @ g.to(q.dtype) @ q).real
            for g in ((up - up.T) / 2, torch.diag(-1j * m))
        ]

    def __init__(self, config: ModelConfig):
        super().__init__()
        h, w = config.grid_size
        L = math.isqrt(config.head_dim)
        gy, gz = (torch.block_diag(*g) for g in zip(*map(self.generators, range(L))))
        colat = torch.pi * (1 - (torch.arange(h, dtype=torch.float64) + 0.5) / h)
        lon = 2 * torch.pi * torch.arange(w, dtype=torch.float64) / w
        rot = torch.matrix_exp(lon.repeat(h).view(-1, 1, 1) * gz)
        rot = rot @ torch.matrix_exp(colat.repeat_interleave(w).view(-1, 1, 1) * gy)

        self.rot: torch.Tensor
        self.register_buffer("rot", rot.float(), persistent=False)

    def forward(self, x) -> torch.Tensor:
        return torch.einsum("nij,bhnj->bhni", self.rot, x)


class PatchEmbed(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        d, p = c.hidden_dim, c.patch_size
        self.proj1 = nn.Conv2d(c.in_channels, d // 2, p, stride=p, bias=False)
        self.proj2 = nn.Conv2d(d // 2, d, 1)

    def forward(self, x):
        return self.proj2(F.silu(self.proj1(x))).flatten(2).transpose(1, 2)


class FinalLayer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        d = config.hidden_dim
        self.adaln = nn.Sequential(
            nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 2 * d)
        )
        self.linear = nn.Linear(
            d, config.patch_size * config.patch_size * config.out_channels, bias=True
        )

    def forward(self, x, c) -> torch.Tensor:
        shift, scale = self.adaln(c).chunk(2, dim=-1)
        x = modulate(norm(x, eps=1e-6), shift, scale)
        with torch.autocast("cuda", enabled=False):
            return self.linear(x)


class PreNormAdaGLU(nn.Module):
    """PiT (arxiv.org/abs/2611.32151) zero-init asymmetric gated input-skip fusion."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w2(norm(x, eps=1e-6))) * self.w1(skip))


class Attention(nn.Module):
    def __init__(self, config: ModelConfig, use_vres: bool = False):
        super().__init__()
        self.num_heads = config.num_heads

        self.qkv = nn.Linear(config.hidden_dim, config.hidden_dim * 3, bias=False)
        self.proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        # Learnable Q gain (OpenAI Parameter Golf)
        self.q_gain = nn.Parameter(torch.full((config.num_heads,), 1.5))
        # Element-wise Gated Attention (NeurIPS 2025)
        self.attn_gate = nn.Linear(config.hidden_dim, config.hidden_dim, bias=True)
        # Per-head value residual v_0 gate (ResFormer / modded-nanogpt), init ~0.05
        self.vres_logit = (
            nn.Parameter(torch.full((config.num_heads,), -2.9)) if use_vres else None
        )

    def forward(
        self, x, rope: RoPE, v0: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, -1).unbind(2)
        q, k, v = norm(q).transpose(1, 2), norm(k).transpose(1, 2), v.transpose(1, 2)
        v_raw = v
        if self.vres_logit is not None and v0 is not None:
            lam = torch.sigmoid(self.vres_logit).to(dtype=v.dtype).view(1, -1, 1, 1)
            v = (1.0 - lam) * v + lam * v0.to(dtype=v.dtype)
        q, k = rope(q), rope(k)
        q = q * self.q_gain.to(dtype=q.dtype)[None, :, None, None]

        out = F.scaled_dot_product_attention(q, k, v)
        # XSA (arxiv.org/abs/2603.09078)
        vn = F.normalize(v, dim=-1)
        out = out - (out * vn).sum(dim=-1, keepdim=True) * vn
        out = out.transpose(1, 2).reshape(B, N, C)
        out = out * torch.sigmoid(self.attn_gate(x))

        return self.proj(out), v_raw


class SwiGLUFFN(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.w12 = nn.Linear(config.hidden_dim, 2 * config.mlp_hidden_dim, bias=False)
        self.w3 = nn.Linear(config.mlp_hidden_dim, config.hidden_dim, bias=False)

    def forward(self, x) -> torch.Tensor:
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class Block(nn.Module):
    def __init__(self, config: ModelConfig, use_pit: bool = False, use_vres: bool = False):
        super().__init__()
        d = config.hidden_dim
        self.attn = Attention(config, use_vres=use_vres)
        self.mlp = SwiGLUFFN(config)
        # SE-adaLN-Zero (arxiv.org/abs/2608.09438)
        self.adaln = nn.Sequential(
            nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 6 * d)
        )
        self.pit_gate = (
            PreNormAdaGLU(d, max(64, int(d * config.pit_gate_ratio)))
            if (use_pit and config.pit_gate_ratio > 0.0)
            else None
        )

    def forward(
        self,
        x,
        c,
        rope: RoPE,
        skip: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.pit_gate is not None and skip is not None:
            x = x + self.pit_gate(x, skip)
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaln(c).chunk(6, dim=-1)
        attn_out, v_raw = self.attn(
            modulate(norm(x, eps=1e-6), shift1, scale1), rope=rope, v0=v0
        )
        x = x + gate1.unsqueeze(1) * attn_out
        x = x + gate2.unsqueeze(1) * self.mlp(
            modulate(norm(x, eps=1e-6), shift2, scale2)
        )
        return x, v_raw


def resize(f: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Bilinear resize to a finer grid, wrapping in longitude."""
    r = size[0] // f.size(-2)
    f = torch.cat([f[..., -1:], f, f[..., :1]], dim=-1)  # wrap east-west
    f = torch.cat([f[..., :1, :], f, f[..., -1:, :]], dim=-2)  # repeat the polar rows
    f = F.interpolate(f, scale_factor=float(r), mode="bilinear", align_corners=False)
    return f[..., r:-r, r:-r]


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.noise_embedder = nn.Linear(config.noise_dim, config.hidden_dim, bias=False)
        self.x_embedder = PatchEmbed(config)

        self.rope = RoPE(config)
        half = config.depth // 2
        self.blocks = nn.ModuleList(
            [
                Block(config, use_pit=(i >= config.pit_start_block), use_vres=(i > 0))
                for i in range(config.depth)
            ]
        )
        # Zero-init U-Net encoder-decoder long skips & per-block x_0 residual highway
        self.unet_gates = nn.Parameter(torch.zeros(half, config.hidden_dim))
        self.x0_lam_x = nn.Parameter(torch.ones(config.depth, config.hidden_dim))
        self.x0_lam_0 = nn.Parameter(torch.zeros(config.depth, config.hidden_dim))
        # Per-channel Lanczos truncate(x) bypass gate: sigmoid(2.0) ~ 0.88 near baseline
        self.trunc_logit = nn.Parameter(torch.full((config.out_channels,), 2.0))
        self.final_layer = FinalLayer(config)

        # spatial noise: one projection per scale
        self.level_noise = nn.ModuleList(
            nn.Linear(config.level_channels, config.hidden_dim, bias=False)
            for _ in NOISE
        )

        self.initialize_weights()

    def initialize_weights(self) -> None:
        def init_xavier(linear) -> None:
            nn.init.xavier_uniform_(linear.weight)
            if linear.bias is not None:
                nn.init.zeros_(linear.bias)

        def init_zero(linear) -> None:
            nn.init.zeros_(linear.weight)
            if linear.bias is not None:
                nn.init.zeros_(linear.bias)

        # patch embedding
        w = self.x_embedder.proj1.weight
        # the 6 h tendency comes last in the input and starts unused
        c = self.config.in_channels - self.config.out_channels
        head = torch.empty(w.shape[0], c * w.shape[2] * w.shape[3])
        nn.init.xavier_uniform_(head)
        with torch.no_grad():
            w[:, :c] = head.view(w.shape[0], c, *w.shape[2:])
            w[:, c:] = 0

        w = self.x_embedder.proj2.weight
        nn.init.normal_(w, std=(self.config.hidden_dim // 2) ** -0.5)
        assert self.x_embedder.proj2.bias is not None
        nn.init.zeros_(self.x_embedder.proj2.bias)

        # noise embedding
        nn.init.normal_(self.noise_embedder.weight, std=0.02)

        for block in self.blocks:
            assert isinstance(block, Block)

            # each logical Muon matrix independently
            for linear, splits in (
                (block.attn.qkv, 3),
                (block.attn.proj, 1),
                (block.mlp.w12, 2),
                (block.mlp.w3, 1),
            ):
                gain = math.sqrt(linear.out_features / splits / linear.in_features)
                for weight in linear.weight.chunk(splits, dim=0):
                    nn.init.orthogonal_(weight, gain=gain)

            init_xavier(block.adaln[0])
            init_zero(block.adaln[2])
            nn.init.zeros_(block.attn.attn_gate.weight)
            nn.init.constant_(block.attn.attn_gate.bias, 2.0)
            if block.pit_gate is not None:
                g = block.pit_gate
                nn.init.orthogonal_(
                    g.w1.weight, gain=math.sqrt(g.w1.out_features / g.w1.in_features)
                )
                nn.init.orthogonal_(
                    g.w2.weight, gain=math.sqrt(g.w2.out_features / g.w2.in_features)
                )
                nn.init.zeros_(g.w3.weight)

        init_xavier(self.final_layer.adaln[0])
        init_zero(self.final_layer.adaln[2])
        init_zero(self.final_layer.linear)

        # spatial noise
        for linear in self.level_noise:
            assert isinstance(linear, nn.Linear)
            nn.init.normal_(linear.weight, std=0.02)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        out_channels = self.config.out_channels
        p = self.config.patch_size
        h, w = self.config.grid_size
        assert h * w == x.shape[1]

        x = x.reshape(x.shape[0], h, w, p, p, out_channels)
        x = x.permute(0, 5, 1, 3, 2, 4)
        return x.reshape(x.shape[0], out_channels, h * p, w * p)

    def level_eps(self, k: int, batch: int, null: int, device) -> torch.Tensor:
        """Noise at scale k on the token grid, (B, N, C), zero for the last `null` rows."""
        c, (h, w) = self.config.level_channels, self.config.grid_size
        s = NOISE[k]
        eps = torch.randn(batch, c, h // s, w // s, device=device)
        eps[batch - null :] = 0
        return resize(eps, (h, w)).flatten(2).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        x_raw: torch.Tensor,
        x_trunc: torch.Tensor,
        null: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast("cuda", enabled=False):
            tw = torch.sigmoid(self.trunc_logit).view(1, -1, 1, 1)
            x_base = torch.lerp(x_raw.float(), x_trunc.float(), tw)

        h = self.x_embedder(x).float()
        z = torch.randn(h.shape[0], self.config.noise_dim, device=h.device)
        z[z.size(0) - null :] = 0
        z = F.silu(self.noise_embedder(z))
        h = h + sum(
            linear(self.level_eps(k, h.size(0), null, h.device))
            for k, linear in enumerate(self.level_noise)
        )
        skip_in = h

        half = self.config.depth // 2
        enc_feats: list[torch.Tensor] = []
        v0: torch.Tensor | None = None
        for i, block in enumerate(self.blocks):
            if i > 0:
                lx = self.x0_lam_x[i].to(dtype=h.dtype).view(1, 1, -1)
                l0 = self.x0_lam_0[i].to(dtype=h.dtype).view(1, 1, -1)
                h = lx * h + l0 * skip_in
            if i >= half:
                j = self.config.depth - 1 - i
                h = h + self.unet_gates[j].to(dtype=h.dtype).view(1, 1, -1) * enc_feats[j]
            h, v_raw = block(h, z, self.rope, skip=skip_in, v0=v0)
            if i == 0:
                v0 = v_raw
            if i < half:
                enc_feats.append(h)

        return self.unpatchify(self.final_layer(h, z)), x_base


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------


def setup_optimizer(model, args):
    c = model.config
    splits = {
        "attn.qkv.weight": (c.head_dim,) * 3 * c.num_heads,
        "mlp.w12.weight": (c.mlp_hidden_dim,) * 2,
        "adaln.2.weight": (c.hidden_dim,) * 6,
    }
    muon_params: defaultdict[tuple[int, ...] | None, list] = defaultdict(list)
    adamw_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("blocks.") and name.endswith(".weight") and param.ndim == 2:
            muon_params[splits.get(name.split(".", 2)[-1])].append(param)
        else:
            adamw_params.append(param)

    param_groups = [
        {
            "params": adamw_params,
            "algorithm": "adamw",
            "beta1": args.adam_betas[0],
            "beta2": args.adam_betas[1],
            "lr": args.adam_lr,
            "weight_decay": args.adam_wd,
        },
        *(
            {
                "params": params,
                "algorithm": "normuon",
                "lr": args.muon_lr,
                "mu": args.muon_momentum,
                "muon_beta2": args.muon_beta2,
                "weight_decay": args.muon_wd,
                "cautious_wd": True,
                "nesterov": True,
                "split_sizes": split,
                "adjust_lr": (
                    None if split == splits["attn.qkv.weight"] else "spectral_norm"
                ),
            }
            for split, params in muon_params.items()
        ),
    ]

    if is_main_process():
        n_adamw = sum(p.numel() for p in adamw_params)
        n_muon = sum(p.numel() for ps in muon_params.values() for p in ps)
        print("  " + "-" * 44)
        print(f"  {'adamw total':>11s}  {n_adamw:>12,d}")
        print(f"  {'muon total':>11s}  {n_muon:>12,d}")
        print(f"  {'total':>11s}  {n_adamw + n_muon:>12,d}")
        print("  " + "-" * 44)

    return NorMuon(
        param_groups,
        distributed_mesh=dist.group.WORLD if dist.is_initialized() else None,
        epsilon=args.adam_eps,
        adjust_lr="spectral_norm",
        use_triton=True,
    )


# ---------------------------------------------------------------------------
# Training Helpers
# ---------------------------------------------------------------------------


@cache
def stats() -> tuple[torch.Tensor, ...]:
    return tuple(s.cuda() for s in load_stats())


@cache
def loss_weights(h: int, k: int) -> torch.Tensor:
    surface = {
        "2m_temperature": 1.5,
        "10m_u_component_of_wind": 0.2,
        "10m_v_component_of_wind": 0.2,
        "mean_sea_level_pressure": 0.6,
    }
    total_13 = sum(max((lvl / 1000) ** 0.5, 0.2) for lvl in PRESSURE_LEVELS)
    total_q = sum(
        max((lvl / 1000) ** 0.5, 0.2) for lvl in PRESSURE_LEVELS if lvl >= 400
    )
    var_scale = {
        "geopotential": (4.0, total_13),
        "u_component_of_wind": (8.0, total_13),
        "v_component_of_wind": (8.0, total_13),
        "temperature": (5.0, total_13),
        "specific_humidity": (4.5, total_q),
    }
    w = torch.tensor(
        [
            surface[v]
            if lvl is None
            else var_scale[v][0] * max((lvl / 1000) ** 0.5, 0.2) / var_scale[v][1]
            for v, lvl in VARIABLES
        ]
    ).view(1, -1, 1, 1)
    w = w / w.sum() * calculate_latitude_weights(h)
    return w.cuda().unfold(2, k, 1).mean(dim=-1)


def truncate(  # 2p Lanczos filter
    x: torch.Tensor, patch_size: int = ModelConfig.patch_size, a: int = 3
) -> torch.Tensor:
    r = a * patch_size
    n = torch.arange(-r, r + 1, device=x.device)
    k = torch.sinc(n / patch_size) * torch.sinc(n / r)
    k = torch.outer(k, k) / k.sum() ** 2
    y = F.pad(F.pad(x, (r, r, 0, 0), mode="circular"), (0, 0, r, r), mode="replicate")
    y = torch.fft.irfft2(
        torch.fft.rfft2(y) * torch.fft.rfft2(k, y.shape[-2:]), y.shape[-2:]
    )
    return y[..., 2 * r :, 2 * r :]


@torch.compile(dynamic=False)
def fair_es(pred: torch.Tensor, target: torch.Tensor, k: int) -> torch.Tensor:
    # Patched Energy Score / k (Pic et al. 2025, Eq. 14)
    m, n = pred.shape[:2]
    i, j = torch.triu_indices(m, m, 1, device=pred.device)
    pred = pred.float()
    d = torch.cat((pred - target, pred[i] - pred[j])).square().flatten(0, 1)
    q = F.pad(d, (0, k - 1, 0, 0), mode="circular")
    q = F.avg_pool2d(q, k, 1).unflatten(0, (-1, n)).clamp_min(1e-30).sqrt()
    return q[:m].mean(0) - q[m:].sum(0) / max(m * (m - 1), 1)  # (n, C, H-k+1, W)


def synoptic_es(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """4x-pooled (16x32) synoptic-scale k=3 patched Energy Score."""
    m, n, _, h, _ = pred.shape
    p_lo = F.avg_pool2d(pred.float().flatten(0, 1), 4, 4).unflatten(0, (m, n))
    t_lo = F.avg_pool2d(target.float(), 4, 4)
    return (loss_weights(h // 4, 3) * fair_es(p_lo, t_lo, 3)).sum(dim=1).mean()


def forward_loss(net, prev, x, y, y2, f, f2, ensembles: int, roll: bool, syn_w: float):
    mean, std, r_std = stats()
    n, k = y.size(0) // 8, 3
    p, d = 3 * n, 2 * n
    x, y, f = x[: p + d].clone(), y[: p + d], f[: p + d]
    x[p + n :] += 0.3 * r_std * torch.randn_like(x[p + n :])
    x_in = torch.cat([x[:p].repeat(ensembles, 1, 1, 1), x[p:]])
    cond = torch.cat([(x - mean) / std, f, (x - prev[: p + d]) / r_std], 1)
    cond = torch.cat([cond[:p].repeat(ensembles, 1, 1, 1), cond[p:]])
    x_tr = truncate(x_in)
    with autocast("cuda", dtype=torch.bfloat16):
        pred, x_base = net(cond, x_in, x_tr, null=d)
    pred_phys = x_base.float() + pred.float() * r_std
    pred_norm = pred_phys / r_std
    w = loss_weights(y.size(-2), k)
    s = pred_norm[: ensembles * p].unflatten(0, (ensembles, p))  # (E, p, C, H, W)
    es = (w * fair_es(s, y[:p] / r_std, k)).sum(dim=1).mean()
    if syn_w > 0.0:
        es = es + syn_w * synoptic_es(s, y[:p] / r_std)
    mae = (w * fair_es(pred_norm[ensembles * p :][None], y[p:] / r_std, k)).sum(dim=1).mean()
    if roll:
        m = 2 * n
        x2 = pred_phys[: ensembles * p].unflatten(0, (ensembles, p))[:, :m].flatten(0, 1)
        x2 = torch.cat([x2[:, :HUMIDITY], F.softplus(x2[:, HUMIDITY:], beta=1e8)], 1)
        x1 = x[:m].repeat(ensembles, 1, 1, 1)  # the true first state
        f2 = f2[:m].repeat(ensembles, 1, 1, 1)
        cond2 = torch.cat([(x2 - mean) / std, f2, (x2 - x1) / r_std], 1)
        x2_tr = truncate(x2)
        with autocast("cuda", dtype=torch.bfloat16):
            pred2, xb2 = net(cond2, x2, x2_tr)
        p2 = ((xb2.float() + pred2.float() * r_std) / r_std).unflatten(0, (ensembles, m))
        es2 = (w * fair_es(p2, y2[:m] / r_std, k)).sum(dim=1).mean()
        if syn_w > 0.0:
            es2 = es2 + syn_w * synoptic_es(p2, y2[:m] / r_std)
        es = (p * es + m * es2) / (p + m)
    return (es + mae) / 2, es


def validate(netp, loader, ds: ERA5Rollout, members: int, step: int) -> None:
    metrics = rollout_metrics(netp, loader, ds, members)
    if not is_main_process():
        return
    log = {
        f"val/{label}/{n}/{h}h": v
        for label, t in metrics.items()
        for h, row in zip(ds.lead_hours, t.tolist())
        for n, v in zip(ds.names, row)
    }
    wandb.log(log, step=step)
    print0(f"[val] step={step}")
    for line in report(metrics, ds, ds.lead_hours):
        print0(f"[val] {line}")


def advance(net, x, f, prev) -> torch.Tensor:
    mean, std, r_std = stats()
    cond = torch.cat([(x - mean) / std, f, (x - prev) / r_std], 1)
    x_tr = truncate(x)
    with autocast("cuda", dtype=torch.bfloat16):
        r, x_base = net(cond, x, x_tr)
    y = x_base.float() + r.float() * r_std
    return torch.cat([y[:, :HUMIDITY], F.softplus(y[:, HUMIDITY:], beta=1e8)], 1)


class Stepper:
    """advance() with the 6 h tendency of each input.

    A forecast's first call gets the initial state with the state 6 h before it
    stacked in front (dataset.ERA5Rollout). Each later call gets the last output
    back, and the stepper supplies its own last input as the previous state.
    """

    def __init__(self, net):
        self.net = net
        self.last: tuple[torch.Tensor, torch.Tensor] | None = None

    def __call__(self, x, f) -> torch.Tensor:
        if self.last is not None and x is self.last[1]:
            prev = self.last[0]
        else:
            assert x.size(1) == 2 * len(VARIABLES), (
                "first input needs its previous state"
            )
            prev, x = (t.contiguous() for t in x.chunk(2, dim=1))
        y = advance(self.net, x, f, prev)
        self.last = (x, y)
        return y


def load(path):
    ckpt = torch.load(path, map_location="cuda", weights_only=False)
    model = Model(ModelConfig(**ckpt["model_config"])).cuda()
    model.load_state_dict(ckpt["model_state"])
    net = torch.compile(model.to(memory_format=torch.channels_last), dynamic=False)
    return Stepper(net)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(args):
    setup_torch(args.seed)
    rank, local_rank, world_size, distributed = setup_distributed()
    is_main = rank == 0
    out = Path("experiments", args.experiment)

    n_init, rem = divmod(args.batch_size, world_size * args.gas * args.ensembles)
    if rem:
        raise ValueError("batch-size must divide by world_size * gas * ensembles")
    per_rank = n_init * args.ensembles
    val_init = max(1, per_rank // args.val_ensemble)
    if is_main:
        out.mkdir(parents=True, exist_ok=True)
        utils.dist.LOG_FILE = out / "log.txt"
        smi = subprocess.check_output(["nvidia-smi"], text=True)
        env = f"python {sys.version}\ntorch {torch.__version__}\n{smi}"
        src = "\n".join(
            Path(f).read_text()
            for f in (__file__, Path(__file__).with_name("dataset.py"))
        )
        utils.dist.LOG_FILE.write_text(f"{src}\n{env}\n")
        print0(" ".join(f"{k}={v}" for k, v in vars(args).items()))
        print0(
            f"[dist] world_size={world_size} gas={args.gas} batch={args.batch_size} "
            f"per_rank={per_rank} n_init={n_init} ensembles={args.ensembles} "
            f"val_init={val_init} val_members={args.val_ensemble}"
        )
    train_loader = setup_dataloader("train", per_rank, seed=args.seed)
    val_loader = setup_dataloader("val", val_init, stride=6)  # faster eval

    ds: ERA5 = train_loader.dataset  # ty: ignore[invalid-assignment]
    val_ds: ERA5Rollout = val_loader.dataset  # ty: ignore[invalid-assignment]
    model_config = ModelConfig(
        input_size=(ds.shape[-2], ds.shape[-1]),
        in_channels=2 * ds.shape[0] + ds.n_forcings,  # state, forcings, tendency
        out_channels=ds.shape[0],
    )
    model = Model(model_config).cuda().to(memory_format=torch.channels_last)
    if is_main:
        model_params = sum(p.numel() for p in model.parameters())
        print0(f"[model] params={model_params:,}")
        wandb.init(
            project="miniwx",
            name=args.experiment,
            config=vars(args)
            | {
                "world_size": world_size,
                "model": asdict(model_config),
                "hidden_dim": model_config.hidden_dim,
                "model_params": model_params,
            },
            mode="online" if args.wandb else "disabled",
            settings=wandb.Settings(quiet=True),
        )

    optimizer = setup_optimizer(model, args)

    decay = round(args.decay * args.steps)
    rollout = round(args.rollout * args.steps)
    ema_start = args.steps - decay
    val_every = args.steps if args.val_every < 0 else args.val_every

    def lr_lambda(step: int) -> float:  # warmup-stable-decay
        if step < args.warmup:
            return (step + 1) / args.warmup
        if decay and step >= args.steps - decay:  # 1 - sqrt (arxiv.org/abs/2508.01483)
            return 1 - math.sqrt(1 - (args.steps - step) / decay)
        return 1.0

    scheduler = LambdaLR(optimizer, lr_lambda)

    # compile the distributed model as one graph: a split per gradient bucket is slower
    torch._dynamo.config.optimize_ddp = False
    net: torch.nn.Module = torch.compile(model, dynamic=False)  # ty: ignore[invalid-assignment]
    if distributed:
        net = DDP(net, device_ids=[local_rank], gradient_as_bucket_view=True)

    netp = Stepper(net)

    def train_step(batches, roll: bool) -> tuple[torch.Tensor, torch.Tensor]:
        optimizer.zero_grad(set_to_none=True)
        loss = torch.zeros((), device="cuda")
        for i, batch in enumerate(batches, 1):
            net.require_backward_grad_sync = i == args.gas  # ty: ignore[invalid-assignment]
            batch = [t.cuda(non_blocking=True) for t in batch]
            total, es = forward_loss(
                net, *batch, args.ensembles, roll, args.synoptic_weight
            )
            (total / args.gas).backward()
            loss += es.detach() / args.gas
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)
        optimizer.step()
        return loss, gnorm

    # warmup
    groups = batched(train_loader, args.gas)
    warmup = next(groups)
    initial = copy.deepcopy((model.state_dict(), optimizer.state_dict()))
    for roll in [False] * 3 + [True] * 3:
        train_step(warmup, roll)
    model.load_state_dict(initial[0])
    optimizer.load_state_dict(initial[1])
    batches = chain([warmup], groups)
    torch.manual_seed(args.seed + rank)

    # train
    ema_params: list[torch.Tensor] | None = None
    train_time, t0 = 0.0, time.perf_counter()
    for step in range(1, args.steps + 1):
        loss, gnorm = train_step(next(batches), step > args.steps - rollout)
        scheduler.step()
        if args.ema_decay > 0.0 and step >= ema_start:
            with torch.no_grad():
                if ema_params is None:
                    ema_params = [p.detach().clone() for p in model.parameters()]
                else:
                    n_ema = step - ema_start
                    d_eff = min(args.ema_decay, (1.0 + n_ema) / (10.0 + n_ema))
                    torch._foreach_lerp_(
                        ema_params, [p.detach() for p in model.parameters()], 1.0 - d_eff
                    )
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        train_time, t0 = train_time + t1 - t0, t1

        if step % 10 == 0:
            if distributed:
                dist.all_reduce(loss, op=dist.ReduceOp.AVG)
            loss, gnorm, lr = loss.item(), gnorm.item(), scheduler.get_last_lr()[0]
            print0(
                f"step:{step}/{args.steps} loss:{loss:.4f} gnorm:{gnorm:.2f} lr:{lr:.2e} "
                f"train_time:{train_time:.1f}s step_avg:{1000 * train_time / step:.1f}ms"
            )
            if is_main:
                log = {"loss": loss, "gnorm": gnorm, "lr": lr, "time": train_time}
                wandb.log({f"train/{k}": v for k, v in log.items()}, step=step)

        if step % val_every == 0:
            validate(netp, val_loader, val_ds, args.val_ensemble, step)
            t0 = time.perf_counter()

    # Copy cooldown EMA weights into the single final checkpoint for eval
    if ema_params is not None:
        with torch.no_grad():
            for p, ep in zip(model.parameters(), ema_params):
                p.copy_(ep)
        netp.last = None

    # final eval
    mem = torch.cuda.max_memory_allocated() >> 20
    print0(f"train_time:{train_time:.1f}s peak_mem:{mem}MiB")
    if is_main:
        torch.save(
            {
                "step": args.steps,
                "model_state": model.state_dict(),
                "model_config": asdict(model_config),
                "config": vars(args),
            },
            out / "final.pt",
        )
    result = evaluate(netp)
    if is_main:
        result |= {"train_seconds": train_time, "args": vars(args)}
        (out / "result.json").write_text(json.dumps(result))
        wandb.log({"score": result["score"]})
        wandb.finish()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(parse_args())
