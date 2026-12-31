# Dense PiT, Gated Attention, Value/U-Net/x0 Skips, Learned Truncation Bypass, Synoptic Energy Score, and Cooldown EMA

This record builds on `multi_level_noise` (`+0.39`) with six changes to `records/15min/train.py` (177.1M parameters, 11,200 steps):

1. **Dense PiT input-skip gating (`PreNormAdaGLU`).** Blocks 1–7 each add a zero-initialized asymmetric gated skip from the initial embedded token state `x_0` (`w3(silu(w2(norm(x))) * w1(x_0))`, `pit_gate_ratio = 1.25`), injecting raw spatial context across depth without disturbing initialization.
2. **Element-wise Gated Attention.** Each attention block applies a data-dependent sigmoid gate (`out * sigmoid(attn_gate(x))`, zero-init weights, bias `+2.0`) to the attention output before `proj`, mitigating attention sinks and stabilizing multi-day autoregressive rollouts.
3. **Zero-cost residual highways (`ValueResidual v_0`, U-Net skips, `x_0` residual highway).** Blocks 1–7 blend block-0 attention values `v_0` into `v` via a per-head sigmoid gate initialized near `0.05`; decoder blocks 4–7 receive zero-initialized symmetric encoder skips (`0..3 -> 7..4`); and blocks 1–7 apply a per-channel learnable blend `λ_x h + λ_0 x_0`.
4. **Learned per-channel truncation bypass.** Replaces the fixed `2p` Lanczos smoothing on the residual anchor with `lerp(x, truncate(x), sigmoid(trunc_logit))` (`+63` parameters, initialized at `sigmoid(2.0) ≈ 0.88`), allowing smooth upper-air fields to retain anti-aliasing while sharper fields (`Q700`, `V850`, `U10`) bypass excessive smoothing at short leads.
5. **Synoptic-scale Energy Score and rebalanced loss weights.** Adds a `4×`-pooled (`16×32`) `k=3` patched fair Energy Score term (`--synoptic-weight 0.20`) alongside the full-resolution term to supervise synoptic-scale spatial covariance, rebalances variable weights (`T2M 1.5`, `U/V10 0.2`, `MSLP 0.6`, `Z 4.0`, `U/V 8.0`, `T 5.0`, `Q 4.5`), and sets `--muon-wd 0.10`.
6. **Cooldown EMA.** Maintains an exponential moving average of model weights (`--ema-decay 0.995`) over the `1 - sqrt` LR cooldown window (final 40% of steps) and copies the EMA weights into the single `final.pt` checkpoint prior to evaluation.

| seed | score | time (s) |
|------|-------|----------|
| 42 | +1.10 | 888 |
| 43 | +0.82 | 885 |
| 44 | +1.00 | 884 |

Mean +0.97 ± 0.14 (std), 886 s. One-sided t-test against the previous best (+0.39): p = 0.0096.

The log and result here are from seed 44 (+1.00%, 884 s) with this exact code.

In controlled 5,000-step ablations on 4×A100 relative to the `#2` anchor (`-2.55%`), each component contributed positively: dense PiT (`+0.91%` to `+0.98%`), element-wise Gated Attention (`+0.37%`), `ValueResidual v_0` + U-Net skips (`+0.23%`), learned truncation bypass (`+0.11%`), `4×` synoptic Energy Score (`+0.10%`), `x_0` residual highway (`+0.09%`), rebalanced weights (`+0.09%`), and cooldown EMA (`+0.06%` to `+0.15%`).

We used an AI coding assistant (Antigravity / Gemini) during exploration, ablation, and implementation; all final code in `records/15min/train.py` was reviewed and verified on 8×H100.
