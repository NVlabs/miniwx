# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
ERA5 datasets and dataloaders.

uv run python dataset.py
"""

import json
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import zarr
from numcodecs import blosc
from torch.utils.data import DataLoader, Dataset

from utils.dist import rank, world_size

zarr.config.set({"threading.max_workers": 1})

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# fmt: off
DATA_PATH = Path(__file__).parents[2] / "data" / "era5_128x64.zarr"
STATS_PATH = Path(__file__).parents[2] / "data" / "stats.json"

SURFACE_VARS = [
    "2m_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "mean_sea_level_pressure",
]

PRESSURE_LEVEL_VARS = [
    "geopotential",
    "u_component_of_wind",
    "v_component_of_wind",
    "temperature",
    "specific_humidity",
]

PRESSURE_LEVELS  = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
VARIABLES: list[tuple[str, int | None]] = [(v, None) for v in SURFACE_VARS] + [
    (v, lvl) for v in PRESSURE_LEVEL_VARS for lvl in PRESSURE_LEVELS
    if v != "specific_humidity" or lvl >= 400
]
NAMES = [v if lvl is None else f"{v}_{lvl}" for v, lvl in VARIABLES]
HUMIDITY = [v for v, _ in VARIABLES].index("specific_humidity")
# fmt: on

# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def _arr(z: zarr.Group, name: str) -> zarr.Array:
    a = z[name]
    assert isinstance(a, zarr.Array)
    return a


def _time_features(t: np.ndarray, lon: np.ndarray) -> torch.Tensor:
    day = t.astype("datetime64[D]")
    hour = (t - day) / np.timedelta64(1, "h")
    doy = (day - t.astype("datetime64[Y]")) / np.timedelta64(1, "D")
    local = 2 * np.pi * (hour[:, None] + lon[None, :] / 15) / 24
    season = np.broadcast_to(2 * np.pi * doy[:, None] / 365.25, local.shape)
    feats = np.stack(
        [np.sin(local), np.cos(local), np.sin(season), np.cos(season)], axis=1
    )
    return torch.from_numpy(feats.astype(np.float32))


def _sunlight(t: np.datetime64, lat: np.ndarray, lon: np.ndarray) -> torch.Tensor:
    h = (t - t.astype("datetime64[Y]")) / np.timedelta64(1, "h")
    h = h + np.linspace(-6, 0, 13)[:, None, None]
    dec = -np.deg2rad(23.44) * np.cos(2 * np.pi * (h / 24 + 10) / 365.25)
    phi = np.deg2rad(lat)[:, None]
    hour = np.cos(2 * np.pi * (h + lon / 15) / 24)
    cosz = np.sin(phi) * np.sin(dec) - np.cos(phi) * np.cos(dec) * hour
    return torch.from_numpy(cosz.clip(0).mean(0, keepdims=True).astype(np.float32))


def load_stats() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Field mean and std, and the std of 6h tendencies, per channel."""
    stats = json.loads(STATS_PATH.read_text())

    def get(lag: str, key: str) -> torch.Tensor:
        return torch.tensor([stats[lag][n][key] for n in NAMES]).view(-1, 1, 1)

    return get("0h", "mean"), get("0h", "std"), get("6h", "std")


def calculate_latitude_weights(h: int) -> torch.Tensor:
    w = torch.cos(torch.deg2rad(torch.linspace(-90 + 90 / h, 90 - 90 / h, h)))
    return (w / w.mean()).view(1, 1, -1, 1)


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


class ERA5(Dataset[tuple[torch.Tensor, ...]]):
    """ERA5 (state at t-6h, x at t, y at t+6h and t+12h, forcings at t+6h and t+12h)
    from the WB2 128x64 zarr."""

    def __init__(self, split: Literal["train", "val"]):
        z = zarr.open_group(DATA_PATH, mode="r")

        hours = np.asarray(_arr(z, "time")[:]).astype("timedelta64[h]")
        t = np.datetime64("1959-01-01") + hours
        bounds = ("1979", "2021") if split == "train" else ("2021", "2022")
        bounds = np.array(bounds, "datetime64[h]")
        self.start, self.stop = np.searchsorted(t, bounds).tolist()

        lat, lon = (np.asarray(_arr(z, k)[:]) for k in ("latitude", "longitude"))
        self.lat_lon = lat, lon
        self._times = t[self.start : self.stop]
        self._time = _time_features(self._times, lon)

        levels = np.asarray(_arr(z, "level")[:]).tolist()
        self._surface = [_arr(z, v) for v in SURFACE_VARS]
        self._pressure = [
            (_arr(z, v), np.array([levels.index(p) for u, p in VARIABLES if u == v]))
            for v in PRESSURE_LEVEL_VARS
        ]

        lsm = np.asarray(_arr(z, "land_sea_mask")[:]).swapaxes(-2, -1)
        oro = np.asarray(_arr(z, "geopotential_at_surface")[:]).swapaxes(-2, -1)
        oro = (oro - oro.mean()) / oro.std()
        sin_lat = np.broadcast_to(np.sin(np.deg2rad(lat))[:, None], lsm.shape)
        self._static = torch.from_numpy(
            np.stack([lsm, oro, sin_lat]).astype(np.float32)
        )

        self.names = NAMES
        self.shape = len(VARIABLES), *lsm.shape
        self.n_forcings = len(self._forcing(0))

    @cache  # noqa: B019
    def _shard(self, path: Path, n: int) -> tuple[np.memmap, np.ndarray]:
        m = np.memmap(path, mode="r")
        return m, m[-16 * n - 4 : -4].view("<u8").reshape(n, 2)

    def _get(self, a: zarr.Array, sl: slice) -> np.ndarray:
        assert a.shards is not None
        n, x = a.shards[0], []
        for t in range(sl.start, sl.stop):
            key = a.metadata.encode_chunk_key((t // n, *[0] * (a.ndim - 1)))
            m, index = self._shard(DATA_PATH / a.path / key, n)
            o, size = index[t % n]
            x.append(blosc.decompress(m[o : o + size]))
        return np.frombuffer(b"".join(x), a.dtype).reshape(-1, *a.shape[1:])

    def _read(self, t: int, n: int) -> torch.Tensor:
        sl = slice(self.start + t, self.start + t + n)
        x = [self._get(a, sl)[:, None] for a in self._surface]
        x += [self._get(a, sl)[:, i] for a, i in self._pressure]
        return torch.from_numpy(np.concatenate(x, axis=1).swapaxes(-2, -1))

    def _forcing(self, t: int) -> torch.Tensor:
        time = self._time[t].unsqueeze(1).expand(-1, self.shape[1], -1)
        sun = _sunlight(self._times[t], *self.lat_lon)
        return torch.cat([self._static, time, sun], dim=0)

    def __len__(self) -> int:
        return self.stop - self.start - 3

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        prev, x, y, y2 = self._read(index, 4)
        return prev, x, y, y2, self._forcing(index + 2), self._forcing(index + 3)


class ERA5Rollout(ERA5):
    """Val 2021 (state at t-6h stacked on x at t, truths at t+6h*steps, forcings at
    t+6h*(1..max(steps)))."""

    def __init__(self, steps: tuple[int, ...]):
        super().__init__("val")
        self.steps = list(steps)
        self.lead_hours = [6 * s for s in steps]

    def __len__(self) -> int:
        return self.stop - self.start - max(self.steps)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xs = self._read(index - 1, max(self.steps) + 2)
        x, xs = torch.cat([xs[0], xs[1]]), xs[1:]
        f = torch.stack([self._forcing(index + m) for m in range(1, len(xs))])
        return x, xs[self.steps], f


# ---------------------------------------------------------------------------
# Dataloaders
# ---------------------------------------------------------------------------


def _shuffled(n: int, seed: int) -> Iterator[int]:
    g = torch.Generator().manual_seed(seed)
    while True:
        yield from torch.randperm(n, generator=g)[rank() :: world_size()].tolist()


def setup_dataloader(
    split: Literal["train", "val"],
    batch_size: int,
    steps: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 20),
    stride: int = 2,  # val 00/12z @ 2 & 6
    seed: int = 0,
) -> DataLoader:
    train = split == "train"
    ds = ERA5("train") if train else ERA5Rollout(steps)
    val = range(stride * rank(), len(ds), stride * world_size())
    return DataLoader(
        ds,
        sampler=_shuffled(len(ds), seed) if train else val,
        batch_size=batch_size,
        drop_last=train,
        pin_memory=True,
        num_workers=8,
        persistent_workers=True,
        prefetch_factor=2,
    )


if __name__ == "__main__":
    ds = ERA5("val")
    lat, lon = ds.lat_lon
    print(
        f"shape={ds.shape} "
        f"lat={tuple(lat.shape)} [{lat.min():+.2f}, {lat.max():+.2f}] "
        f"lon={tuple(lon.shape)} [{lon.min():+.2f}, {lon.max():+.2f}]"
    )

    for split in ("train", "val"):
        ds = ERA5(split)
        _, x, y, _, f, _ = ds[0]
        print(f"{split:>5s}: len={len(ds)} range=[{ds.start}, {ds.stop})")
        for name, t in (("x", x), ("y", y), ("f", f)):
            print(
                f"  {name:>6s}={tuple(t.shape)} {t.dtype} "
                f"mean={float(t.mean()):+.3f} std={float(t.std()):.3f}"
            )
