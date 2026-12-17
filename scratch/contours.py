# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Z500 contours for the page's checkpoint panels: ERA5 and the ensemble-mean
forecast at a few leads from one initial condition, for every saved checkpoint
of a run (same members and noise each time), as SVG paths on a north-polar
stereographic disk.

uv run -m docs.project.scratch.contours main-ckpt
"""

import argparse
import json
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import torch
from cartopy.util import add_cyclic_point
from shapely.geometry import LineString

from dataset import ERA5Rollout
from train import Model, ModelConfig, advance

DATA = ccrs.PlateCarree()
PROJ = ccrs.NorthPolarStereo()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("experiment")
    p.add_argument("--index", type=int, default=972)  # 2021-09-01 00z
    p.add_argument("--days", type=int, nargs="+", default=[1, 3, 5])
    p.add_argument("--members", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--levels", type=float, nargs=3, default=[4800, 6000, 120])  # m
    p.add_argument("--edge", type=float, default=20)  # outer latitude of the disk
    p.add_argument("--size", type=int, default=400)  # SVG viewBox width
    p.add_argument(
        "--loss", default="docs/project/assets/figures/loss.json"
    )  # stops must match
    p.add_argument("--out", default="docs/project/assets/figures/z500.json")
    return p.parse_args()


class Disk:
    """Lon/lat -> compact SVG paths on a size x size disk whose rim is `edge` N."""

    def __init__(self, edge: float, size: int, tol: float = 0.6):
        self.edge, self.size, self.tol = edge, size, tol
        self.r = -float(PROJ.transform_point(0, edge, DATA)[1])

    def path(self, lonlat: np.ndarray) -> str:
        """Pieces of a lon/lat line inside the disk, simplified, as relative moves."""
        lonlat = np.asarray(lonlat, dtype=float)
        inside = lonlat[:, 1] >= self.edge - 1.5  # a little past the rim, clipped later
        bounds = np.flatnonzero(np.diff(np.r_[0, inside.astype(int), 0]))
        out = []
        for a, b in zip(bounds[::2], bounds[1::2]):
            if b - a < 2:
                continue
            xy = PROJ.transform_points(DATA, lonlat[a:b, 0], lonlat[a:b, 1])[:, :2]
            xy = (xy * [1, -1] / self.r + 1) * self.size / 2
            pts = (
                np.asarray(LineString(xy).simplify(self.tol).coords).round().astype(int)
            )
            pts = pts[np.r_[True, np.any(pts[1:] != pts[:-1], axis=1)]]
            if len(pts) < 2:
                continue
            d = np.diff(pts, axis=0)
            out.append(f"M{pts[0, 0]} {pts[0, 1]}" + "".join(f"l{u} {v}" for u, v in d))
        return "".join(out)


def contour_paths(field, lat, lon, levels, disk) -> str:
    v, lc = add_cyclic_point(field, coord=lon)
    m = lat >= disk.edge - 6  # contour past the rim so lines reach it
    cs = plt.contour(lc, lat[m], v[m], levels)
    out = [
        disk.path(seg)
        for p in cs.get_paths()
        for seg in p.to_polygons(closed_only=False)
    ]
    plt.close("all")
    return "".join(out)


def coast_path(disk: Disk) -> str:
    feature = cfeature.NaturalEarthFeature("physical", "coastline", "110m")
    return "".join(
        disk.path(np.asarray(line.coords))
        for geom in feature.geometries()
        for line in getattr(geom, "geoms", [geom])
    )


@torch.inference_mode()
def main(args: argparse.Namespace) -> None:
    root = Path("experiments", args.experiment)
    paths = sorted(root.glob("step_*.pt"), key=lambda p: int(p.stem[5:]))
    paths.append(root / "final.pt")
    leads = [4 * d for d in args.days]
    ds = ERA5Rollout(steps=tuple(leads))
    x, ys, f = (t.cuda() for t in ds[args.index])
    cz = ds.names.index("geopotential_500")
    lat, lon = ds.lat_lon
    levels = np.arange(args.levels[0], args.levels[1] + 1, args.levels[2])
    disk = Disk(args.edge, args.size)

    def draw(z: np.ndarray) -> str:
        return contour_paths(z / 9.80665, lat, lon, levels, disk)

    truth = [draw(ys[i, cz].float().cpu().numpy()) for i in range(len(leads))]

    # one model compiled once, as train.load does; each checkpoint is copied into it
    config = torch.load(paths[0], map_location="cpu", weights_only=False)
    model = Model(ModelConfig(**config["model_config"])).cuda()
    model = model.to(memory_format=torch.channels_last)
    netp = partial(advance, torch.compile(model, dynamic=False))
    n, steps, frames = args.members, [], []
    for path in paths:
        ckpt = torch.load(path, map_location="cuda", weights_only=False)
        model.load_state_dict(ckpt["model_state"], strict=True)
        steps.append(int(ckpt["step"]))
        del ckpt
        torch.manual_seed(args.seed)  # same noise for every checkpoint
        y, frame = x.expand(n, -1, -1, -1), []
        for s in range(1, max(leads) + 1):
            y = netp(y, f[s - 1].expand(n, -1, -1, -1))
            if s in leads:
                frame.append(draw(y[:, cz].float().mean(0).cpu().numpy()))
        frames.append(frame)
    assert steps == sorted(steps), steps

    if Path(args.loss).exists():
        stops = json.loads(Path(args.loss).read_text())["stops"]
        assert stops == steps, f"loss stops {stops} != checkpoint steps {steps}"

    data = {
        "size": args.size,
        "leads": [6 * s for s in leads],
        "steps": steps,
        "coast": coast_path(disk),
        "truth": truth,
        "frames": frames,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    print(f"saved -> {out} ({out.stat().st_size / 1e3:.0f} KB)", flush=True)


if __name__ == "__main__":
    main(parse_args())
