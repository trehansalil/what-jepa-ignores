# E4: linear probes on released checkpoints

Run 2026-12-25. Code: `e4_pretrained.py`, `e4_data.py`, `e4_models.py`, `e4_probe.py`, `requirements-e4.txt`. Numbers: `results/e4_probe.json`, `.csv`, `e4_meta.json` (pinned revisions).

**This compares released checkpoints, not training methods.** Pretraining data (IN-1K for I-JEPA and MAE, 142M curated images plus distillation for DINOv2), model size (ViT-H vs ViT-L) and patch grid all differ. Repeat this wherever these numbers appear.

## Headline: mean of patch tokens, last layer

| Encoder | CIFAR100 top-1 % (10k train) | Pets top-1 % | dSprites position R2 | dSprites RMSE (position steps) |
|---|---|---|---|---|
| I-JEPA H/14 [^norm] | 81.6 | 90.4 | 0.996 | 0.80 |
| MAE H/14 | 77.0 | 86.8 | 0.999 | 0.46 |
| DINOv2 L/14 | 91.2 | 92.3 | 0.997 | 0.77 |
| Random-init ViT-H/14 | 16.8 | 10.8 | 0.913 | 3.85 |
| Raw pixels | 16.5 | 11.2 | 0.849 | 5.06 |
| Guess the mean | 1.0 | 2.7 | 0 | 13.04 |

RMSE is the root mean squared Euclidean distance over (x, y), the same definition as E1 (it is sqrt(2) times a per-coordinate RMSE; MAE in the JSON stays per coordinate). One position step is about 1.03 px of the 64 px image. E1 and E4 errors are still not comparable: different images and position units.

[^norm]: ImageNet normalisation: 81.6 on CIFAR100 (10k). With the Hugging Face config values (mean and std 0.5) the same probe gives 75.1. See the normalisation section.

## Secondary features

| Encoder | Feature | CIFAR100 (10k) | Pets | dSprites R2 |
|---|---|---|---|---|
| I-JEPA | last 4 layers | 82.6 | 92.4 | 0.998 |
| I-JEPA | 4x4 grid | | | 0.999 |
| MAE | last 4 / CLS / grid | 78.0 / 79.2 / - | 87.4 / 90.8 / - | 0.9995 / 0.998 / 0.9996 |
| DINOv2 | last 4 / CLS / grid | 91.2 / 91.9 / - | 91.8 / 96.4 / - | 0.999 / 0.982 / 0.9995 |
| Random | last 4 / grid | 17.7 / - | 11.3 / - | 0.956 / 0.986 |

## Sanity rows

| Model, feature | Ours | Published | Status |
|---|---|---|---|
| I-JEPA H/14, last 4, CIFAR100 full 50k/10k | 87.33 (mean last layer 86.30) | 87.5 | matches |
| DINOv2 L/14, CLS, CIFAR100 full 50k/10k | 93.55 | 93.4 | matches |
| DINOv2 L/14, CLS, Pets | 96.4 | 96.6 | matches |
| DINOv2 L/14, CLS, CIFAR100 10k/5k | 91.9 | 93.4 | lower, smaller train set |
| MAE H/14, CLS, CIFAR100 full 50k/10k | 84.19 | 83.9 (DINOv2 paper, Table 8) | close; the I-JEPA paper reports 77.3 under its own protocol |

## I-JEPA normalisation

The Hugging Face `preprocessor_config.json` for `ijepa_vith14_1k` says mean and std 0.5. The official repo's `src/transforms.py` defaults to ImageNet mean and std. With the HF values the linear probe loses accuracy:

| I-JEPA | HF config (0.5) | ImageNet stats |
|---|---|---|
| CIFAR100 10k, mean / last 4 | 75.1 / 77.8 | 81.6 / 82.6 |
| Pets, mean / last 4 | 89.6 / 91.5 | 90.4 / 92.4 |
| dSprites R2, mean | 0.996 | 0.996 |

Our protocol first specified the HF values (0.5); using ImageNet statistics for the headline departs from it. Both variants are in the JSON (`ijepa_h14` = HF config, `ijepa_h14_imnorm` = ImageNet).

## Sizes and protocol

- CIFAR100: stratified 10,000 train, 5,000 test. Sanity cells: official 50,000 / 10,000.
- Pets: official 3,680 train, 3,669 test.
- dSprites: fixed pool of 15,000 sampled from 737,280; 3 seeded splits of 10,000 / 5,000. Min to max across seeds is within 0.001 R2.
- Classification: standardised features, logistic regression, C chosen on 20% of train, then refit. One seed.
- Position: ridge regression, alpha chosen on 20% of train.
- Preprocessing: CIFAR100 and dSprites resized straight to 224 (nothing cut); Pets short side 256, centre crop 224. Raw pixels: 32x32 RGB (CIFAR100), 64x64 RGB (Pets), 64x64 grey (dSprites).
- MAE: `mask_ratio=0` and ordered noise, because MAE shuffles tokens even with no masking.
- dSprites labels checked against the sprite centroid: corr(x label, column) 0.998, corr(y label, row) 0.998, cross term 0.02. Stored pixel values are stretched to 0/255 if they arrive as 0/1.
- Random baseline: one initialisation (seed 0), I-JEPA architecture and 0.5 normalisation.

## Caveats

- dSprites position does not separate the pretrained models much, and a random ViT already reaches 0.91 to 0.99. Do not read it as evidence that any method keeps or ignores position. Mean pooling still keeps position because each token carries it.
- Random-init last-4 classification probes stopped at the 600-iteration limit, so those two numbers may be slightly low.
- The CIFAR100 I-JEPA last-4 (ImageNet stats, 10k) probe chose C=1, the second-highest grid value.
- The probe grid was widened for edge cells: random-init dSprites alpha (last 4: 0.943 before, 0.956 after).
- I-JEPA weights are CC BY-NC 4.0: keep them out of the public repo.
