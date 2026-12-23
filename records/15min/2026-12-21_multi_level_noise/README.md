# Split ensemble batch, multi-level noise, the previous state, and reshaped loss weights

This record builds on `roll2w`, the split multi-step rollout, with four changes.

The first is the split ensemble batch from Jason Stock's autoresearch write-up on the [project page](https://nvlabs.github.io/miniwx/), under "Agentic Findings." Of every 8 samples, 3 initial states get 2 noisy members each, scored by the fair energy score. Another 2 states get no noise, and absolute error scores them. One of them has white noise of 0.3 tendency-std on its input. The loss averages the ensemble and absolute-error terms. In the last 20% of steps, 2 of every 3 noisy states also take a second step from their own forecast. Both steps enter the ensemble term, weighted by sample count. A direct reader for the sharded zarr loads the extra frames, and the distributed model compiles as one graph. Training runs 13,500 steps.

The second is multi-level noise. Besides the global noise vector, each member gets 8 channels of white noise on token grids of 4×8, 8×16, and 16×32. Bilinear interpolation that wraps in longitude resizes each field to the full token grid. One linear layer per scale projects it to the model width, and the sum joins the tokens before the first block. Zero-noise states get no spatial noise.

The third is the previous state as input. Each step also receives the 6 h tendency, the current state minus the state 6 h before it, divided by the tendency standard deviation. These 63 extra input channels start with zero weights. The second training step takes the true first state as its previous state. In evaluation the rollout dataset stacks the state 6 h before each initial time in front of it. A small stepper then keeps each step's input for the next step.

The fourth reshapes the loss weights of the pressure levels. Each upper-air variable's weight now spreads over its levels in proportion to the square root of p/1000 instead of p/1000. All pressure levels weigh 4 times more, and the u and v winds on them twice as much again. The surface fields drop from 31% of the loss to 8%. In 5-minute runs, a factor of 2 instead of 4 lost 0.28, a factor of 8 lost 0.35, and a factor of 1 lost 0.66. Equal weight for the winds lost 0.09.

| seed | score | time (s) |
|------|-------|----------|
| 42 | +0.50 | 850 |
| 43 | +0.48 | 827 |
| 44 | +0.27 | 851 |
| 45 | +0.26 | 874 |
| 46 | +0.44 | 866 |
| 47 | +0.41 | 838 |
| 48 | +0.23 | 855 |
| 49 | +0.46 | 855 |
| 50 | +0.37 | 865 |
| 51 | +0.49 | 852 |

Mean +0.39 ± 0.10 (std), 853 s. One-sided t-test against the previous best (-3.70): p = 4e-16.

The log and result here are from seed 51 with this code. The other seeds ran the same computation from an earlier layout of the code, which reproduces seed 51 exactly.

The 10-seed mean rose with each change: -0.56 with the split batch and noise, then -0.34 with the previous state and +0.39 with the reshaped weights. The noise and the second step together raise the spread-skill ratio at 72 h from 0.93 to 0.99.

We used Claude (Claude Code) for this experiment.
