# what-jepa-ignores

A JEPA predicts a summary of what comes next instead of its pixels, so it is free to throw details away. This repo checks **which** details small JEPAs throw away, on a moving dot with three kinds of background noise.

The moving dot with fresh and fixed noise is the experiment of [Sobal et al. (2022)](https://arxiv.org/abs/2211.10831). We replicate it and add an EMA target, SIGReg and a background shared by all videos.

## Results

- [RESULTS.md](RESULTS.md): the toy experiment (E1 to E3), its controls and its limits.
- [RESULTS-E4.md](RESULTS-E4.md): probes on released I-JEPA, MAE and DINOv2 encoders (E4). This compares checkpoints, not training methods.

This is a toy with one dot, three seeds and a small encoder. It does not show how large pretrained models behave.

## Run

Toy experiment:

```
pip install -r requirements.txt
python -m pytest test_maths.py
python e1_toy.py tune
python e1_toy.py grid
python followups.py sweep longrun mechanism variants
```

Finished cells under `results/` are skipped, so delete that folder first to train from scratch. The runs used Apple silicon (MPS), which is not bit-for-bit repeatable.

Pretrained probes (downloads several GB of model weights):

```
pip install -r requirements-e4.txt
python e4_pretrained.py --help
```

Model weights and datasets keep their own licences. The I-JEPA weights are CC BY-NC 4.0.

SIGReg is implemented here from the description in [LeJEPA](https://arxiv.org/abs/2511.08544); no code is copied from its repository. Its lambda is not comparable to the paper's.
