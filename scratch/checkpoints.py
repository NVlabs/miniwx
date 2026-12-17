# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Data for the page's checkpoint maps: every saved checkpoint of a run reruns the
same forecast (initial condition, members, noise) and we keep the six scrubber
fields at one lead, packed like docs/project/scratch/scrubber.py.

By default each frame is the ensemble-mean error against ERA5 at 48 h, on one
symmetric range per field; with --member it is that member's field instead.

uv run -m docs.project.scratch.checkpoints arb3-ckpt
uv run -m docs.project.scratch.checkpoints arb3-ckpt --days 15 --member 1
"""

import argparse
import json
import math
from functools import partial
from pathlib import Path

import numpy as np
import torch

from dataset import ERA5Rollout
from docs.project.scratch.scrubber import (
    CHANNELS,
    FIELDS,
    coastline,
    orient,
    pack,
    values,
    write,
)
from train import Model, ModelConfig, advance


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("experiment")
    p.add_argument("--index", type=int, default=972)  # 2021-09-01 00z
    p.add_argument("--days", type=float, default=2)
    p.add_argument("--members", type=int, default=16)
    p.add_argument("--member", type=int, default=None)  # None: ensemble-mean error
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--loss", default="docs/project/assets/figures/loss.json"
    )  # stops must match
    p.add_argument("--out", default="media/ckpt")
    return p.parse_args()


def ceil2(v: float) -> float:
    """Round up to two significant figures."""
    m = 10 ** (math.floor(math.log10(v)) - 1)
    return round(math.ceil(v / m) * m, 6)


@torch.inference_mode()
def main(args: argparse.Namespace) -> None:
    root = Path("experiments", args.experiment)
    paths = sorted(root.glob("step_*.pt"), key=lambda p: int(p.stem[5:]))
    paths.append(root / "final.pt")
    lead = round(args.days * 4)
    ds = ERA5Rollout(steps=(lead,))
    x, ys, f = (t.cuda() for t in ds[args.index])
    c = [ds.names.index(name) for name in CHANNELS]
    lon, n = ds.lat_lon[1], args.members
    truth, lon0 = orient([ys[0, c].float().cpu().numpy()], lon)
    truth = values(truth)  # per field (1, H, W)

    # one model compiled once, as train.load does; each checkpoint is copied into it
    config = torch.load(paths[0], map_location="cpu", weights_only=False)
    model = Model(ModelConfig(**config["model_config"])).cuda()
    model = model.to(memory_format=torch.channels_last)
    netp = partial(advance, torch.compile(model, dynamic=False))
    steps, frames = [], []
    for path in paths:
        ckpt = torch.load(path, map_location="cuda", weights_only=False)
        model.load_state_dict(ckpt["model_state"], strict=True)
        steps.append(int(ckpt["step"]))
        del ckpt
        torch.manual_seed(args.seed)  # same noise for every checkpoint
        y = x.expand(n, -1, -1, -1)
        for s in range(lead):
            y = netp(y, f[s].expand(n, -1, -1, -1))
        if args.member is None:  # mean over members of each field, minus ERA5
            members = values(orient(list(y[:, c].float().cpu().numpy()), lon)[0])
            frames.append([v.mean(0) - t[0] for v, t in zip(members, truth)])
        else:
            one = values(orient([y[args.member, c].float().cpu().numpy()], lon)[0])
            frames.append([v[0] for v in one])
    assert steps == sorted(steps), steps

    if Path(args.loss).exists():
        stops = json.loads(Path(args.loss).read_text())["stops"]
        assert stops == steps, f"loss stops {stops} != checkpoint steps {steps}"

    vals = [np.stack([fr[k] for fr in frames]) for k in range(len(FIELDS))]
    if args.member is None:
        # one symmetric range per field, wide enough for the early checkpoints
        ranges = []
        for v in vals:
            r = ceil2(float(np.percentile(np.abs(v), 99)))
            ranges.append((-r, r))
        sprite, fields = pack(vals, ranges, cmap="RdBu_r")
        for fd in fields:
            fd["label"] += " error"
    else:
        sprite, fields = pack(vals, ref=slice(-1, None))  # final checkpoint
    h, w = vals[0].shape[-2:]
    meta = {
        "init": str(ds._times[args.index])[:13] + ":00Z",
        "width": w,
        "height": h,
        "lon0": lon0,
        "steps": steps,
        "lead": 6 * lead,
        "kind": "error" if args.member is None else "member",
        "fields": fields,
        "coast": coastline(),
    }
    write(Path(args.out), "ckpt", sprite, meta)

    clipped = (sprite == 0) | (sprite == 255)
    per = clipped.reshape(len(steps), h, -1).mean(axis=(1, 2))
    print("clipped fraction by checkpoint:", " ".join(f"{p:.3f}" for p in per))
    print("ranges:", {fd["label"]: fd["hi"] for fd in fields})


if __name__ == "__main__":
    main(parse_args())
