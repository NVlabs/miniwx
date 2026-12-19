# Split multi-step rollout with multi-level noise

This record combines two changes on top of the base model.

The first is `roll2w`, the split multi-step rollout from the project page. Each rank trains 3 initial states with 2 noisy members each, scored by the fair energy score. It also trains 2 states with zero noise, scored by absolute error, one of them with white noise of 0.3 tendency-std on its input. In the last 20% of steps, two of the member pairs also take a second step from their own forecast and score it. A sharded loader reads the extra frames.

The second is multi-level noise. The base model draws one 32-dimensional noise vector per member and step, the same at every grid point. This change adds spatial noise at three scales: 8 channels of white noise on token grids of 4×8, 8×16, and 16×32. Bilinear interpolation that wraps in longitude resizes each field to the full token grid. One linear layer per scale projects the field to the model width, and the sum joins the tokens before the first block. Zero-noise rows get no spatial noise. `--noise bands` uses band-limited noise on the sphere instead and scored the same in our tests.

The distributed model is also compiled as one graph. The step count is 13,500, so that training stays under 900 s.

| seed | score | time (s) |
|------|-------|----------|
| 42 | -0.43 | 842 |
| 43 | -0.66 | 848 |
| 44 | -0.41 | 850 |
| 45 | -0.60 | 847 |
| 46 | -0.66 | 849 |
| 47 | -0.72 | 856 |
| 48 | -0.58 | 840 |
| 49 | -0.46 | 847 |
| 50 | -0.54 | 837 |
| 51 | -0.58 | 844 |

The mean over 10 seeds is -0.56, with a standard deviation of 0.10 points. With the same compile setting and about 15,000 steps, `roll2w` alone scored -1.28, -1.11, and -1.20 on seeds 42 to 44. The noise improves every lead group and raises the spread-skill ratio at 72 h from 0.93 to 0.98.

We used claude for this experiment.
