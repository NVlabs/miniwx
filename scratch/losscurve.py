# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Training-loss data for the page's loss curve: the logged loss every 10 steps,
the step where the two-step rollout term joins the loss (the logged value
changes meaning there), and the elapsed training time at each scrubber stop.

uv run -m docs.project.scratch.losscurve main-ckpt --every 500 --roll 1.0
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

LINE = re.compile(
    r"^step:(\d+)/\d+ loss:([\d.]+) \S+ \S+ train_time:([\d.]+)s", re.MULTILINE
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("experiment")
    p.add_argument("--every", type=int, default=450)  # steps between scrubber stops
    p.add_argument(
        "--roll", type=float, default=0.8
    )  # two-step loss after this fraction
    p.add_argument("--out", default="docs/project/assets/figures/loss.json")
    return p.parse_args()


def main(args: argparse.Namespace) -> None:
    log = Path("experiments", args.experiment, "log.txt").read_text()
    step, loss, time = np.array(
        [tuple(map(float, m.groups())) for m in LINE.finditer(log)]
    ).T
    total = int(step[-1])
    stops = np.arange(args.every, total + 1, args.every)
    at = np.searchsorted(step, stops)
    data = {
        "step0": int(step[0]),
        "dstep": int(step[1] - step[0]),
        "break": int(args.roll * total),
        "loss": [round(float(v), 4) for v in loss],
        "stops": stops.tolist(),
        "time": [int(5 * round(v / 5)) for v in time[at]],  # seconds, nearest 5
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    print(f"saved -> {out} ({len(loss)} points, {len(stops)} stops)", flush=True)


if __name__ == "__main__":
    main(parse_args())
