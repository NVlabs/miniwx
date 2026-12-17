# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Data for the page's forecast scrubber: one ensemble member, six fields, every
12 h to day 15 on the native grid. Fields are quantized to 8 bits over a fixed
per-field range and tiled into one grayscale PNG (fields across, leads down);
a JSON sidecar holds the ranges, colormaps, lead times and coastlines.

uv run -m docs.project.scratch.scrubber arb3
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from dataset import ERA5Rollout
from train import load

# channels, label, unit, to display units, colormap, range rounding, symmetric
FIELDS = [
    (
        ("specific_humidity_700",),
        "Q700",
        "g kg⁻¹",
        lambda q: q * 1e3,
        "YlGnBu",
        0.5,
        False,
    ),
    (("geopotential_500",), "Z500", "m", lambda z: z / 9.80665, "viridis", 10, False),
    (("u_component_of_wind_200",), "U200", "m s⁻¹", lambda u: u, "PuOr_r", 5, True),
    (
        ("mean_sea_level_pressure",),
        "MSLP",
        "hPa",
        lambda p: p / 100,
        "RdBu_r",
        1,
        False,
    ),
    (
        ("10m_u_component_of_wind", "10m_v_component_of_wind"),
        "10 m wind",
        "m s⁻¹",
        np.hypot,
        "magma_r",
        1,
        False,
    ),
    (("2m_temperature",), "T2M", "°C", lambda t: t - 273.15, "Spectral_r", 1, False),
]
CHANNELS = list(dict.fromkeys(ch for chans, *_ in FIELDS for ch in chans))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("experiment")
    p.add_argument("--index", type=int, default=972)  # 2021-09-01 00z
    p.add_argument("--days", type=int, default=15)
    p.add_argument("--every", type=int, default=2)  # model steps (6 h) per frame
    p.add_argument("--members", type=int, default=16)
    p.add_argument("--member", type=int, default=1)  # cleanest of 16 at seed 0
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="docs/project/assets/figures")
    return p.parse_args()


def coastline() -> str:
    """Natural Earth 110m coastlines as one SVG path in (lon, -lat) degrees."""
    parts = []
    feature = cfeature.NaturalEarthFeature("physical", "coastline", "110m")
    for geom in feature.geometries():
        for line in getattr(geom, "geoms", [geom]):
            xy = np.asarray(line.coords)
            parts.append("M" + "L".join(f"{a:.1f},{-b:.1f}" for a, b in xy))
    return "".join(parts)


def orient(frames: list[np.ndarray], lon: np.ndarray) -> tuple[np.ndarray, float]:
    """Model-grid frames -> (T, C, H, W) with longitude -180..180 and north up."""
    shift = len(lon) // 2
    lon0 = float(lon[shift] - 360 if lon[shift] >= 180 else lon[shift])
    return np.roll(np.stack(frames), shift, axis=-1)[..., ::-1, :], lon0


def values(data: np.ndarray) -> list[np.ndarray]:
    """(..., C, H, W) channels -> one array of display values per field, (..., H, W)."""
    return [
        convert(*(data[..., CHANNELS.index(ch), :, :] for ch in chans))
        for chans, _, _, convert, *_ in FIELDS
    ]


def pack(
    vals: list[np.ndarray],
    ranges: list[tuple[float, float]] | None = None,
    ref=slice(None),
    cmap: str | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """8-bit sprite (rows: frames, columns: fields) and per-field ranges and colormaps.

    `vals` holds one (T, H, W) array per field. Ranges come from `ranges` if given,
    else from frames `ref`, rounded outward; values outside them are clipped.
    """
    tiles, fields = [], []
    for k, (v, (_, label, unit, _, fcmap, step, symmetric)) in enumerate(
        zip(vals, FIELDS)
    ):
        if ranges:
            lo, hi = ranges[k]
        elif symmetric:
            hi = float(np.ceil(np.abs(v[ref]).max() / step) * step)
            lo = -hi
        else:
            lo = float(np.floor(v[ref].min() / step) * step)
            hi = float(np.ceil(v[ref].max() / step) * step)
        q = np.round((np.clip(v, lo, hi) - lo) / (hi - lo) * 255)
        tiles.append(q.astype(np.uint8))
        lut = plt.get_cmap(cmap or fcmap)(np.linspace(0, 1, 256))[:, :3]
        fields.append(
            {
                "label": label,
                "unit": unit,
                "lo": lo,
                "hi": hi,
                "lut": (lut * 255).round().astype(np.uint8).tobytes().hex(),
            }
        )
    q = np.stack(tiles)  # (F, T, H, W)
    n_f, n_t, h, w = q.shape
    return q.transpose(1, 2, 0, 3).reshape(n_t * h, n_f * w), fields


def write(out: Path, name: str, sprite: np.ndarray, meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sprite, "L").save(out / f"{name}.png", optimize=True)
    (out / f"{name}.json").write_text(json.dumps(meta, separators=(",", ":")))
    print(f"saved -> {out}/{name}.png {sprite.shape}, {out}/{name}.json", flush=True)


@torch.inference_mode()
def main(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    netp = load(Path("experiments", args.experiment, "final.pt"))
    steps = args.days * 4
    ds = ERA5Rollout(steps=(steps,))
    x, _, f = (t.cuda() for t in ds[args.index])
    c = [ds.names.index(name) for name in CHANNELS]
    y, frames = x.expand(args.members, -1, -1, -1), []
    for s in range(1, steps + 1):
        y = netp(y, f[s - 1].expand(args.members, -1, -1, -1))
        if s % args.every == 0:
            frames.append(y[args.member, c].float().cpu().numpy())
    data, lon0 = orient(frames, ds.lat_lon[1])
    sprite, fields = pack(values(data))
    t0 = str(ds._times[args.index])
    meta = {
        "init": f"{t0[:10]}T{t0[11:13]}:00Z",
        "width": data.shape[-1],
        "height": data.shape[-2],
        "lon0": lon0,
        "leads": [6 * args.every * (i + 1) for i in range(len(frames))],
        "fields": fields,
        "coast": coastline(),
    }
    write(Path(args.out), "forecast", sprite, meta)


if __name__ == "__main__":
    main(parse_args())
