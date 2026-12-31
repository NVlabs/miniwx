![miniwx banner](docs/banner.png)

**A NanoGPT-inspired playground for small-scale AI weather forecasting.** miniwx is designed to be minimal and easy to modify, while including the core components needed to train models and generate autoregressive rollouts. The baseline trains a global probabilistic model at 2.8° resolution in under 15 minutes on a single 8×H100 node, with skill comparable to ECMWF's IFS ensemble (IFS-ENS) at the same resolution.

This repository is inspired by [nanochat](https://github.com/karpathy/nanochat) and the lineage of [speedruns](https://github.com/KellerJordan/modded-nanogpt), where GPT-2 level LLMs can be trained efficiently and drive innovation. Our goal is to enable the same for AI weather modeling. With fast experiments, we can quickly learn what works, design new algorithms, study their training behaviors ([Simon et al. 2026](https://arxiv.org/abs/2604.21691)), then lean on scaling laws ([Kaplan et al. 2020](https://arxiv.org/abs/2001.08361)) to carry these to larger models and higher resolutions.

Organizational minimalism and the small scale is what makes this possible. Everything needed to train a new model is within [`train.py`](train.py), where you and your agents can explore (see [Autoresearch](#autoresearch)).

## Forecast Leaderboard (15 minutes)

The base model in [`train.py`](train.py) and [`dataset.py`](dataset.py) stays fixed and maintains more general changes to use as a starting point. Specific to the leaderboard  are source files in [`records/15min`](records/15min) that tracks the current record.

The goal is the best probabilistic forecast within 15 minutes of training on 8×H100. Evaluation uses 16-member, 15-day ensemble forecasts initialized every 00/12z in 2021. Validation time is not included in the total time.

We measure the fair continuous ranked probability score (CRPS) across nine variables $V$ (T2M, U10, MSLP, T850, V850, Q700, Z500, U500, T500) and 30 lead times $S$, from 12 hours to 15 days in 12-hour increments. The score compares these with IFS-ENS using the geometric mean of their ratios:

$$
\text{score} = 100 \left[ 1 - \exp\left( \frac{1}{|V||S|} \sum_{v \in V} \sum_{s \in S} \log \frac{\text{CRPS}_{v,s}}{\text{CRPS}^{\text{IFS}}_{v,s}} \right) \right].
$$

A score of zero indicates parity and positive values beat the IFS-ENS. **Higher is better**. Model forecasts are verified against ERA5. The IFS-ENS reference is recomputed on the same grid and initial conditions, and verified against HRES analysis (HRES-fc0). The current best scores are shown below:

| # | score (↑) | time (s) | Description | Date | Author + Info |
|---|-------|----------|-------------|------|--------------|
| 0 | -4.53 | 843 | base model, 10-seed mean | Nov 9 2026 | @stockeh, [log](records/15min/2026-11-09_baseline) |
| 1 | -3.70 | 864 | split multistep cooldown (roll2w), 10-seed mean | Dec 21 2026 | @stockeh, [log](records/15min/2026-12-21_roll2w), [PR](https://github.com/NVlabs/miniwx/pull/3) |
| 2 | +0.39 | 853 | split ensemble batch + multi-level noise + previous state + reshaped loss weights, 10-seed mean | Dec 21 2026 | @Dibyajyoti-Chakraborty, [log](records/15min/2026-12-21_multi_level_noise), [PR](https://github.com/NVlabs/miniwx/pull/1) |
| 3 | +0.97 | 886 | dense PiT + gated attn + vres/unet/x0 skips + learned trunc bypass + synoptic ES + cooldown EMA, 3-seed mean | Dec 31 2026 | @radiradev, [log](records/15min/2026-12-31_dense_pit_gated_attn) |

### Rules

- **Modify**. Edit only `records/15min/train.py` and `records/15min/dataset.py`: model, optimizer, loss, data loading, variable weights, etc. are all fair game.
- **Output**. Forecasts must exist at 6-hourly intervals from any initial condition, but need not be single-step autoregressive. None of the 63 output channels can be removed: 4 surface variables (t2m, u/v10m, mslp), z/u/v/t on 13 pressure levels, and q >400 hPa.
- **Score**. A single final checkpoint must produce the score from [`utils/eval.py`](utils/eval.py) on heldout data from every 00/12z initial condition in 2021. Records must beat the current best score at p < 0.05 under a one-sided t-test over at least 3 seeds. Submissions may be rerun on other seeds before they are accepted.

To submit a record, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Getting Started

### Setup

We use [uv](https://docs.astral.sh/uv/) for dependencies and default to PyTorch 2.14 for CUDA 12.6, which runs on H100/A100 with any driver ≥ 525. Data are ERA5 fields from [WeatherBench 2](https://sites.research.google/weatherbench/), conservatively regridded to a 2.8125° equiangular lat–lon grid (128×64), with 1979–2020 used for training and 2021 for validation. One script installs uv (if missing), syncs the environment from `uv.lock`, and downloads the data (**166 GiB**) from WeatherBench 2's public bucket, stored with one timestep per chunk and one file per year:

```bash
bash scripts/bootstrap.sh              # data goes in data/
bash scripts/bootstrap.sh /path/to/dir # data goes in /path/to/dir, linked from data/
bash scripts/bootstrap.sh /path/to/store.zarr # existing store, linked from data/
```

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

### Train

The default model trains for ~15 minutes on 8×H100, then evaluates the final checkpoint.

```bash
uv run torchrun --standalone --nproc_per_node=8 train.py                # base model
uv run torchrun --standalone --nproc_per_node=8 records/15min/train.py  # current record
```

For one GPU, use `uv run python train.py --gas 8` to accumulate gradients over 8 microbatches while keeping the same global batch size.

Runs write to `experiments/<name>/` (default: `experiments/default/`):

- `log.txt`: source, environment, and run logs.
- `final.pt`: final model checkpoint.
- `result.json`: training time, score, and metrics for each variable and lead time.

Use `--experiment <name>` to name a run and `--wandb` to (optionally) log to Weights & Biases.

![miniwx forecast maps](docs/maps.png)

### Evaluate

```bash
# 15-day, 16-member forecasts every 00/12z in 2021
uv run torchrun --standalone --nproc_per_node=8 -m utils.eval --experiment default

# CRPS, RMSE, and SSR plots against IFS-ENS
uv run -m plotting.score default

# power spectra, to check that forecasts stay sharp
uv run -m plotting.spectra default

# animated forecast vs. truth
uv run -m plotting.generate --experiment default
```

![miniwx headline](docs/headline.png)

## Autoresearch

Fast training makes agent-driven experiments practical. We can simply use language to steer a change and comprehensively explore more concepts. A minimal instruction set is given in [docs/autoresearch.md](docs/autoresearch.md), where an agent edits `train.py` and runs short, fixed-budget training jobs, one after another. It logs every change and keeps only those that improve skill. A better, but more involved, team-based approach is described in [docs/orchestration.md](docs/orchestration.md).

Training for 5 minutes is usually enough to see an improvement. The simplest way to get there (from the base commit) is to reduce total steps and increase weight decay (`--steps 5000 --muon-wd 0.25`). It also helps to cache compiled artifacts (Triton, CuTeDSL, etc.). Then, we tell our agents:

```md
/goal follow docs/autoresearch.md and keep going until I stop you.
```

After a couple of hours, the log shows which experiments were `kept`, and a figure like the one below shows how much each change mattered. This is one of many ways to automate research, so adjust it to your liking.

![miniwx autoresearch](docs/autoresearch.png)

## File Structure

```
├── train.py      # model, optimizer, loss, and training loop
├── dataset.py    # ERA5 datasets and dataloaders
├── utils/        # evaluation and distributed setup
├── plotting/     # scores, spectra, and forecast animations
├── scripts/      # bootstrap, data rechunking, and Slurm
├── data/         # normalization stats and IFS-ENS reference
├── docs/         # autoresearch instructions and figures
└── records/      # current record code and logs of leaderboard runs
```

## License

This project is licensed under the Apache License 2.0; see [LICENSE](LICENSE). Data and figure attributions are in [NOTICE](NOTICE). Third-party dependencies are installed separately and are not distributed with this source; [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists each one with its version and license.

## Citation

```bibtex
@article{stock2026miniwx,
  author = {Jason Stock},
  title = {miniwx: A Playground for Small-Scale AI Weather Forecasting},
  journal = {NVIDIA Research},
  year = {2026},
  note = {https://github.com/NVlabs/miniwx}
}
```

**Acknowledgements**: thanks to Scott Martin, Nicholas Geneva, Jaideep Pathak, Akshay Subramaniam, Suman Ravuri, Noah Brenowitz, and Mike Pritchard at NVIDIA for valuable discussions and feedback.