# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
uv run python train.py
uv run torchrun --standalone --nproc_per_node=8 train.py --noise grid
uv run torchrun --standalone --nproc_per_node=8 train.py --noise bands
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
from functools import cache, partial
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
    a("--noise",         type=str,   default="grid", choices=NOISE)  # spatial noise added to the tokens (none = global noise only)
    # schedule
    a("--steps",         type=int,   default=13500)               # total training steps
    a("--warmup",        type=int,   default=50)                  # linear LR warmup steps
    a("--decay",         type=float, default=0.4)                 # 1-sqrt LR cooldown, fraction of --steps (0 = none)
    a("--grad-norm",     type=float, default=float("inf"))        # grad clipping norm (inf = disabled)
    # eval
    a("--val-every",     type=int,   default=3000)                # validate every N steps (-1 = last step only)
    a("--val-ensemble",  type=int,   default=8)                   # ensemble members for validation
    a("--ckpt-every",    type=int,   default=0)                   # save step_<N>.pt every N steps (0 = off)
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


# Spatial noise at three scales, added to the tokens ahead of the first block:
#   grid   white noise on token grids pooled by these factors, resized to the full grid
#   bands  noise on the sphere below these spherical-harmonic degrees
NOISE = {"none": (), "grid": (8, 4, 2), "bands": (4, 8, 16)}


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
    level_noise: str = "none"
    level_channels: int = 8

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


class Attention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads = config.num_heads

        self.qkv = nn.Linear(config.hidden_dim, config.hidden_dim * 3, bias=False)
        self.proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        # Learnable Q gain (OpenAI Parameter Golf)
        self.q_gain = nn.Parameter(torch.full((config.num_heads,), 1.5))

    def forward(self, x, rope: RoPE) -> torch.Tensor:
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, -1).unbind(2)
        q, k, v = norm(q).transpose(1, 2), norm(k).transpose(1, 2), v.transpose(1, 2)
        q, k = rope(q), rope(k)
        q = q * self.q_gain.to(dtype=q.dtype)[None, :, None, None]

        x = F.scaled_dot_product_attention(q, k, v)
        # XSA (arxiv.org/abs/2603.09078)
        vn = F.normalize(v, dim=-1)
        x = x - (x * vn).sum(dim=-1, keepdim=True) * vn
        x = x.transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)
        return x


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
    def __init__(self, config: ModelConfig):
        super().__init__()
        d = config.hidden_dim
        self.attn = Attention(config)
        self.mlp = SwiGLUFFN(config)
        # SE-adaLN-Zero (arxiv.org/abs/2608.09438)
        self.adaln = nn.Sequential(
            nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 6 * d)
        )

    def forward(self, x, c, rope: RoPE) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaln(c).chunk(6, dim=-1)
        x = x + gate1.unsqueeze(1) * self.attn(
            modulate(norm(x, eps=1e-6), shift1, scale1), rope=rope
        )
        x = x + gate2.unsqueeze(1) * self.mlp(
            modulate(norm(x, eps=1e-6), shift2, scale2)
        )
        return x


def sphere_basis(h: int, w: int, lmax: int) -> torch.Tensor:
    """Real spherical harmonics up to degree lmax on the h x w token grid, (h * w, (lmax + 1)^2).

    They are orthonormal under the cell-area weights, then scaled so that a
    standard normal draw of their coefficients has unit variance at every cell.
    """
    colat = torch.pi * (1 - (torch.arange(h, dtype=torch.float64) + 0.5) / h)
    lon = 2 * torch.pi * torch.arange(w, dtype=torch.float64) / w
    x, sin = colat.cos(), colat.sin()
    columns = []
    for m in range(lmax + 1):
        waves = [torch.cos(m * lon)] + ([torch.sin(m * lon)] if m else [])
        below, here = torch.zeros_like(x), sin**m  # associated Legendre, degree m
        for degree in range(m, lmax + 1):
            columns += [torch.outer(here, wave).flatten() for wave in waves]
            step = (2 * degree + 1) * x * here - (degree + m) * below
            below, here = here, step / (degree + 1 - m)
    weights = sin.repeat_interleave(w)
    weights = weights / weights.sum()
    y = torch.stack(columns, 1) * weights.sqrt()[:, None]
    q, _ = torch.linalg.qr(y / y.norm(dim=0))
    basis = (q / weights.sqrt()[:, None]).float()
    return basis * basis.square().sum(1).mean().rsqrt()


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
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.depth)])
        self.final_layer = FinalLayer(config)

        # spatial noise: one projection per scale
        self.level_noise = nn.ModuleList(
            nn.Linear(config.level_channels, config.hidden_dim, bias=False)
            for _ in NOISE[config.level_noise]
        )
        if config.level_noise == "bands":
            for k, lmax in enumerate(NOISE["bands"]):
                basis = sphere_basis(*config.grid_size, lmax)
                self.register_buffer(f"basis{k}", basis, persistent=False)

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
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))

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
        if self.config.level_noise == "bands":  # band-limited on the sphere
            basis = getattr(self, f"basis{k}")
            eps = torch.randn(batch, basis.size(1), c, device=device)
            eps[batch - null :] = 0
            return basis @ eps
        s = NOISE["grid"][k]  # white on a pooled grid
        eps = torch.randn(batch, c, h // s, w // s, device=device)
        eps[batch - null :] = 0
        return resize(eps, (h, w)).flatten(2).transpose(1, 2)

    def forward(self, x, null: int = 0) -> torch.Tensor:
        x = self.x_embedder(x).float()
        z = torch.randn(x.shape[0], self.config.noise_dim, device=x.device)
        z[z.size(0) - null :] = 0
        z = F.silu(self.noise_embedder(z))
        if self.level_noise:
            x = x + sum(
                linear(self.level_eps(k, x.size(0), null, x.device))
                for k, linear in enumerate(self.level_noise)
            )

        for block in self.blocks:
            x = block(x, z, self.rope)

        return self.unpatchify(self.final_layer(x, z))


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
        "2m_temperature": 1.0,
        "10m_u_component_of_wind": 0.1,
        "10m_v_component_of_wind": 0.1,
        "mean_sea_level_pressure": 1.0,
    }
    total = sum(max(lvl / 1000, 0.2) for lvl in PRESSURE_LEVELS)
    w = torch.tensor(
        [
            surface[v] if lvl is None else max(lvl / 1000, 0.2) / total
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


def forward_loss(net, x, y, y2, f, f2, ensembles: int, roll: bool):
    mean, std, r_std = stats()
    n, k = y.size(0) // 8, 3
    p, d = 3 * n, 2 * n
    x, y, f = x[: p + d], y[: p + d], f[: p + d]
    x[p + n :] += 0.3 * r_std * torch.randn_like(x[p + n :])
    cond = torch.cat([(x - mean) / std, f], 1)
    cond = torch.cat([cond[:p].repeat(ensembles, 1, 1, 1), cond[p:]])
    with autocast("cuda", dtype=torch.bfloat16):
        pred = net(cond, null=d)
    # Field Truncation AIFS-CRPS (arxiv.org/abs/2412.15832)
    target, w = (y - truncate(x)) / r_std, loss_weights(y.size(-2), k)
    s = pred[: ensembles * p].unflatten(0, (ensembles, p))  # (E, n, C, H, W)
    es = (w * fair_es(s, target[:p], k)).sum(dim=1).mean()
    mae = (w * fair_es(pred[ensembles * p :][None], target[p:], k)).sum(dim=1).mean()
    if roll:
        m = 2 * n
        x2 = (truncate(x[:m]) + s[:, :m] * r_std).flatten(0, 1)
        x2 = torch.cat([x2[:, :HUMIDITY], F.softplus(x2[:, HUMIDITY:], beta=1e8)], 1)
        cond = torch.cat([(x2 - mean) / std, f2[:m].repeat(ensembles, 1, 1, 1)], 1)
        with autocast("cuda", dtype=torch.bfloat16):
            pred = net(cond)
        pred = (pred + truncate(x2) / r_std).unflatten(0, (ensembles, m))
        es2 = fair_es(pred, y2[:m] / r_std, k)
        es = (p * es + m * (w * es2).sum(dim=1).mean()) / (p + m)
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


def advance(net, x, f) -> torch.Tensor:
    mean, std, r_std = stats()
    with autocast("cuda", dtype=torch.bfloat16):
        r = net(torch.cat([(x - mean) / std, f], 1))
    y = truncate(x) + r * r_std
    y[:, HUMIDITY:] = F.softplus(y[:, HUMIDITY:], beta=1e8)
    return y


def load(path):
    ckpt = torch.load(path, map_location="cuda", weights_only=False)
    model = Model(ModelConfig(**ckpt["model_config"])).cuda()
    model.load_state_dict(ckpt["model_state"])
    net = torch.compile(model.to(memory_format=torch.channels_last), dynamic=False)
    return partial(advance, net)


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
        src = "\n".join(Path(f).read_text() for f in (__file__, "dataset.py"))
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
        in_channels=ds.shape[0] + ds.n_forcings,
        out_channels=ds.shape[0],
        level_noise=args.noise,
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

    netp = partial(advance, net)

    def train_step(batches, roll: bool) -> tuple[torch.Tensor, torch.Tensor]:
        optimizer.zero_grad(set_to_none=True)
        loss = torch.zeros((), device="cuda")
        for i, (x, y, y2, f, f2) in enumerate(batches, 1):
            net.require_backward_grad_sync = i == args.gas  # ty: ignore[invalid-assignment]
            x, y, y2, f, f2 = (t.cuda(non_blocking=True) for t in (x, y, y2, f, f2))
            total, es = forward_loss(net, x, y, y2, f, f2, args.ensembles, roll)
            (total / args.gas).backward()
            loss += es.detach() / args.gas
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)
        optimizer.step()
        return loss, gnorm

    def save(step: int, path: Path) -> None:
        state = {
            "step": step,
            "model_state": model.state_dict(),
            "model_config": asdict(model_config),
            "config": vars(args),
        }
        torch.save(state, path)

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
    train_time, t0 = 0.0, time.perf_counter()
    for step in range(1, args.steps + 1):
        loss, gnorm = train_step(next(batches), step > 0.8 * args.steps)
        scheduler.step()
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

        if args.ckpt_every and step % args.ckpt_every == 0 and step < args.steps:
            if is_main:
                save(step, out / f"step_{step}.pt")
            t0 = time.perf_counter()

    # final eval
    mem = torch.cuda.max_memory_allocated() >> 20
    print0(f"train_time:{train_time:.1f}s peak_mem:{mem}MiB")
    if is_main:
        save(args.steps, out / "final.pt")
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
