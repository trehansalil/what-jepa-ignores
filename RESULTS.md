# E1 to E3 results: what a small JEPA ignores on a moving dot

Metric: ridge-probe error for dot position on held-out videos, in pixels (RMSE of the Euclidean distance), mean of 3 seeds. Guessing the mean position gives about 11.0 px. Lower is better. Full numbers with min and max: `results/e1_summary.csv`; per run: `results/e1_cells.csv`.

"This autoencoder-style predictor" (pixel arm) encodes frame t, predicts an embedding from it and the action, and decodes that to the pixels of frame t+1.

## Sanity row (replicates Sobal et al., arXiv 2211.10831)

| sanity | alpha 0.5 | alpha 1.0 | alpha 1.5 | status |
|---|---|---|---|---|
| VICReg, fresh noise | 0.25 | 0.58 | 1.35 | works |
| VICReg, frozen noise | 10.85 | 11.02 | 11.02 | fails (chance) |

**Sanity: pass** on the stated criterion (works under fresh noise, fails under frozen noise at alpha 1 or more). One difference: here VICReg already fails at alpha 0.5, while our reading of Sobal Fig. 3 (by eye) has fixed uniform noise still fine at 0.5. We train one step ahead (Sobal unrolls many steps), use 32x32 frames and our own noise scaling. We did not test which of these matters.

## E1: all methods

| method | none | fresh 0.5 | fresh 1.0 | fresh 1.5 | frozen 0.5 | frozen 1.0 | frozen 1.5 |
|---|---|---|---|---|---|---|---|
| this autoencoder-style predictor | 0.06 | 1.34 | 3.11 | 4.28 | 1.41 | 1.98 | 10.97 |
| JEPA, no anti-collapse | 11.05 | 11.01 | 11.04 | 11.04 | 11.01 | 11.01 | 11.02 |
| JEPA + EMA | 0.04 | 1.02 | 7.62* | 11.04 | 7.53* | 11.04 | 11.03 |
| JEPA + VICReg | 0.09 | 0.25 | 0.58 | 1.35 | 10.85 | 11.02 | 11.02 |
| JEPA + SIGReg | 0.07 | 0.23 | 0.71 | 1.45 | 10.88 | 11.02 | 11.01 |
| untrained encoder | 3.01 | 9.31 | 10.76 | 10.97 | 9.23 | 10.70 | 10.93 |
| linear probe on raw pixels | 0.00 | 6.66 | 9.41 | 10.31 | 6.63 | 9.38 | 10.27 |
| matched filter, one frame | 0.41 | 0.45 | 2.57 | 10.15 | 0.45 | 2.61 | 10.27 |

\* Seeds disagree. EMA fresh 1.0: 10.93, 1.57, 10.37. EMA frozen 0.5: 11.02, 0.54, 11.04.

The matched filter correlates one frame with a Gaussian template and takes the argmax. Nothing is fitted, and it answers in whole pixels (hence about 0.41 px with no noise). It shows that at alpha 0.5 and 1.0 a single frozen-noise frame still says where the dot is. At 1.5 this simple filter mostly fails on fresh and frozen noise alike.

## How far the frozen-noise claim goes

Same frozen noise, other settings:

| setting | alpha 0.5 | alpha 1.0 |
|---|---|---|
| VICReg weight 0.3, 1, 3 | 11.00, 11.01, 11.01 | 11.01, 11.01, 11.01 |
| SIGReg lambda 0.01 | 10.51 (10.40 to 10.61) | 11.01 |
| SIGReg lambda 0.03 | 11.01 | 11.01 |
| SIGReg lambda 0.1 | 7.59: **one seed of 3 reaches 0.77**, two stay at chance | 11.01 |

The same weights with no noise all train (VICReg 0.12, 0.15, 0.18; SIGReg 0.10, 0.15, 0.25).

At alpha 1.0, VICReg (0.1), SIGReg (0.003) and EMA (0.99) trained for 30000 steps and probed every 5000 stay at about 11.0 px at every checkpoint, in all seeds.

So, what the runs show: in this setup, at alpha 1.0, none of the tested VICReg weights (0.1, 0.3, 1, 3), SIGReg lambdas (0.003, 0.01, 0.03, 0.1) or EMA at decay 0.99 learned position from frozen-noise videos, up to the steps tried (30000 for the three main settings, 10000 for the others). At alpha 0.5 failure is usual but not certain: one SIGReg seed (lambda 0.1) and one EMA seed succeeded. The autoencoder-style predictor succeeded at 0.5 and 1.0. This is not a claim that JEPA cannot do it.

## What the embedding holds (alpha 1.0, 10000 steps)

Retrieval: for each of 4000 test videos, is the nearest frame t+1 embedding its own (chance 0.00025). Background R2: linear read-out of the 1024 noise pixels from the frame-t embedding. A linear map from 128 dimensions can explain at most about 0.125 of independent pixels.

| encoder | noise | retrieval | background R2 | within-video share | position px |
|---|---|---|---|---|---|
| VICReg | frozen | 1.000 | 0.014 | 0.000 | 11.01 |
| SIGReg | frozen | 0.999 | 0.009 | 0.000 | 11.01 |
| EMA | frozen | 1.000 | 0.065 | 0.002 | 11.01 |
| untrained | frozen | 1.000 | 0.048 | 0.048 | 10.70 |
| VICReg | fresh | 0.004 | -0.001 | 0.20 | 0.58 |
| SIGReg | fresh | 0.004 | -0.001 | 0.20 | 0.71 |
| EMA | fresh | 0.001 | 0.000 | 0.75 (seeds differ) | 7.63 |
| untrained | fresh | 0.000 | 0.048 | 0.99 | 10.76 |

- Under frozen noise the trained embeddings identify the video almost perfectly. An untrained encoder does too, because the noise dominates the input, so retrieval alone is not evidence of learning.
- What training changes is the within-video share: it goes to about 0, so the embedding barely moves when the dot moves.
- VICReg and SIGReg keep less linearly readable background than the untrained encoder. They hold something that identifies the video, not a linear copy of the background pixels.

## EMA variants under fresh noise

One change at a time from the main EMA run. No combinations were tried.

| variant | no noise | fresh 1.0 | fresh 1.5 |
|---|---|---|---|
| main run (decay 0.99) | 0.04 | 7.62 (1 of 3 seeds works) | 11.04 |
| LayerNorm on target | 0.03 | 10.86 (0 of 3) | 10.99 |
| decay 0.996 | 0.04 | 7.79 (1 of 3) | 11.02 |
| decay 0.999 | 0.05 | 7.67 (1 of 3) | 11.03 |
| predictor learning rate x10 | 0.12 | 10.99 (0 of 3) | 11.03 |

None of these fixed it. The collapse under fresh noise is a result about this small EMA setup, not about EMA in general.

## E2: collapse diagnostics (main runs)

Embedding std is the mean per-dimension standard deviation on test videos. Rank is the effective rank (Roy and Vetterli). "Within" is the share of embedding variance that comes from change inside one video.

| method, condition | probe px | std | rank | within |
|---|---|---|---|---|
| no anti-collapse, any | ~11 (shared: 10.2 to 10.9) | 0.000 | not meaningful | not meaningful |
| VICReg, fresh 1.0 | 0.58 | 0.81 | 17 | 0.20 |
| VICReg, frozen 1.0 | 11.02 | 0.87 | 14 | 0.000 |
| SIGReg, frozen 1.0 | 11.02 | 1.06 | 11 | 0.000 |
| EMA, frozen 1.0 | 11.04 | 2.37 | 76 | 0.002 |
| EMA, fresh 1.5 | 11.04 | 0.000 | not meaningful | not meaningful |
| autoencoder-style, frozen 1.5 | 10.97 | 0.22 | 63 | 0.03 |

- Frozen noise with VICReg, SIGReg or EMA is not the usual collapse: the embeddings are spread out but hardly change inside a video.
- Effective rank ignores scale, so it is meaningless when std is about 0.

## E3: one background shared by all videos (control)

| method | shared 0.5 | shared 1.0 | shared 1.5 |
|---|---|---|---|
| this autoencoder-style predictor | 0.08 | 0.10 | 2.81 (seeds 7.85, 0.35, 0.24) |
| JEPA, no anti-collapse | 10.92 | 10.80 | 10.24 |
| JEPA + EMA | 0.06 | 0.07 | 0.09 |
| JEPA + VICReg | 0.11 | 0.12 | 0.13 |
| JEPA + SIGReg | 0.08 | 0.09 | 0.10 |
| untrained encoder | 4.02 | 4.35 | 4.35 |
| linear probe on raw pixels | 0.00 | 0.00 | 0.00 |
| matched filter, one frame | 0.44 | 1.66 | 9.67 |

A noise image shared by every video does little harm to VICReg, SIGReg and EMA (error rises slightly with alpha). The large failure is with a background that differs between videos and stays fixed within one. A shared background cancels exactly in a linear probe on raw pixels, so that row is trivial here.

## Surprising or negative

- EMA was the best JEPA arm with no noise but collapsed under *fresh* noise. Its frozen-noise failure therefore cannot be put down to slow features alone.
- The autoencoder-style predictor survived frozen noise at 1.0 (1.98 px, better than the matched filter) and failed at 1.5. Under fresh noise it was clearly worse than VICReg and SIGReg.
- At fresh 1.5, VICReg and SIGReg (about 1.4 px) read position far better than the matched filter.
- SIGReg and VICReg behaved almost the same at the tuned weights.

## Tuning (no-noise case only, seed 100, not used in results)

Probe error in px; "c" marks a collapsed run.

| method | weight: error | chosen |
|---|---|---|
| EMA decay | 0.9: 0.039, 0.95: 0.040, 0.99: 0.038, 0.996: 0.042, 0.999: 0.043 | 0.99 |
| VICReg weight | 0.01: c, 0.03: 1.41, 0.1: 0.091, 0.3: 0.113, 1: 0.160, 3: 0.201 | 0.1 |
| SIGReg lambda | 0.0001: c, 0.0003: c, 0.001: c, 0.003: 0.065, 0.01: 0.098, 0.03: 0.171, 0.1: 0.242, 0.3: 0.357 | 0.003 |

The grid was extended downwards once, because the first choices sat on its lower edge. The chosen VICReg and SIGReg weights are close to the point where training collapses. The autoencoder-style predictor and the no-anti-collapse arm have no weight to tune; the shared learning rate was not tuned.

### Guard weights with 3 seeds (added 2026-12-25)

The table above is unchanged: it is seed 100 only, and the weights were chosen from it. For VICReg and SIGReg, the six weights that had no other clean-frame run were repeated with seeds 1 and 2 (`tune_seeds.py`, `results/tune_seeds.csv`, raw files in `results/tune_seeds/`). Seed 100 values are read from `results/tune/`.

| method, weight | seed 100 | seed 1 | seed 2 | loss at seeds 100, 1, 2 |
|---|---|---|---|---|
| VICReg 0.01 | 11.09 c | 11.05 c | 11.08 c | 0.009900, 0.009900, 0.009900 |
| VICReg 0.03 | 1.41 | 1.49 | 1.24 | 0.0130, 0.0134, 0.0134 |
| SIGReg 0.0001 | 11.09 c | 11.04 c | 10.94 c | 0.010293, 0.010292, 0.010292 |
| SIGReg 0.0003 | 11.09 c | 10.71 c | 10.82 c | 0.030877 (all three) |
| SIGReg 0.001 | 11.03 c | 10.07 c | 11.09 c | 0.102924 (all three) |
| SIGReg 0.3 | 0.357 | 0.327 | 0.343 | 0.579, 0.460, 0.556 |

"c" still means collapsed: embedding std at most 0.000031 and loss equal to the penalty for a constant output. In some of these runs the probe reads a little position from the tiny remaining variation (down to 10.07 px), so "c" does not always mean exactly 11.0 px.

The other guard weights already had clean-frame runs with seeds 0, 1, 2 (not seed 100). Mean (min to max), from `results/e1_summary.csv` and `results/sweep.csv`: VICReg 0.1: 0.088 (0.083 to 0.090), 0.3: 0.116 (0.110 to 0.119), 1: 0.155 (0.143 to 0.167), 3: 0.185 (0.178 to 0.189). SIGReg 0.003: 0.069 (0.061 to 0.077), 0.01: 0.100 (0.098 to 0.104), 0.03: 0.150 (0.141 to 0.155), 0.1: 0.250 (0.235 to 0.261).

The order of the weights by error is the same as in the seed 100 table. EMA decays 0.9 and 0.95 are not guard weights in this sense and remain at one seed. No frozen-noise or fresh-noise run was added.

Our SIGReg lambda multiplies our own statistic (times N, our quadrature, added to the prediction loss), so it is **not comparable** to the lambda in the LeJEPA paper.

## Setup

- World: 32x32 frames, Gaussian dot (sigma 1 px, peak 1), action uniform in plus or minus 4 px per axis; the realised displacement is given to the predictor. Noise is uniform on [0, alpha], added without clipping. New videos are generated for every batch.
- Model: 3 strided conv layers and a linear layer to 128 dimensions, no normalisation layers; MLP predictor. The pixel arm adds a deconvolution decoder.
- Losses: prediction MSE; VICReg adds w * (variance hinge + covariance / 25); SIGReg adds lambda * the Epps-Pulley statistic (times N) on 256 random directions, 17 points on t in [0, 3], doubled by symmetry, applied to each time step separately. Our own implementation.
- Training: 10000 steps, batch 256, Adam 1e-3, seeds 0, 1, 2.
- Probe: 8000 videos to fit, 2000 to pick the ridge penalty (grid up to 1e4), 4000 held out. Online encoder for EMA (the target encoder gives nearly the same numbers, see `target_encoder_rmse`). The grid was widened after the main runs and the baselines regenerated; trained-model cells that had picked the old top value (100) were all at chance and were not rerun.
- Software and hardware: Python 3.12.13, PyTorch 2.16.0 (MPS), NumPy 2.5.5, macOS 27.0.1, Apple M4 Pro, 64 GB.

## Limits

- A toy with one dot, three seeds, one-step prediction, small encoder. It does not show how large pretrained JEPA models behave.
- The moving dot with fresh and fixed noise is Sobal et al.'s experiment; we replicate it and add EMA, SIGReg and the shared-background control.
- MPS training is not bit-for-bit repeatable.

## Run

```
python -m pytest test_maths.py
python e1_toy.py tune
python e1_toy.py grid
python followups.py sweep longrun mechanism variants
python tune_seeds.py
```

Finished cells are skipped on rerun; a cell made with other steps or weight stops the run. Set `JEPA_GPU_LOCK` to a directory path to serialise GPU use with other jobs. Follow-up numbers: `results/{sweep,longrun,mechanism,variants}.csv` and `_summary.csv`.
