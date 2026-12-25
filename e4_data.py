"""Datasets for E4: pinned Hub revisions, deterministic subsamples, shared 224 px preprocessing."""
import io

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

DATASETS = {
    "dsprites": ("dpdl-benchmark/dsprites", "4ee51f5b3e7ce916a5d6c1722b4f976874e54073",
                 {"train": "data/train-00000-of-00001.parquet"}),
    "pets": ("timm/oxford-iiit-pet", "089695c834a7deb60505b7cc506672db1c31a6aa",
             {"train": "data/train-00000-of-00001.parquet",
              "test": "data/test-00000-of-00001.parquet"}),
    "cifar100": ("uoft-cs/cifar100", "aadb3af77e9048adbea6b47c21a81e47dd092ae5",
                 {"train": "cifar100/train-00000-of-00001.parquet",
                  "test": "cifar100/test-00000-of-00001.parquet"}),
}


def read_split(name, split):
    repo, rev, files = DATASETS[name]
    path = hf_hub_download(repo, files[split], repo_type="dataset", revision=rev)
    return pd.read_parquet(path)


def decode(cell):
    return Image.open(io.BytesIO(cell["bytes"]))


def stratified(labels, n, seed):
    """Indices of about n items with equal counts per class."""
    if n is None or n >= len(labels):
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    per = n // len(classes)
    picked = [rng.choice(np.flatnonzero(labels == c), per, replace=False) for c in classes]
    return np.sort(np.concatenate(picked))


def dsprites_image(cell):
    """Binary sprites may be stored as 0/1; stretch to 0/255 so the shape is visible."""
    a = np.asarray(decode(cell).convert("L"), dtype=np.uint8)
    if a.max() <= 1:
        a = a * 255
    return Image.fromarray(a)


def load(name, sizes):
    """Return dict with PIL images, labels and an is_test flag (dSprites has no official split)."""
    if name == "dsprites":
        df = read_split(name, "train")
        rng = np.random.default_rng(0)
        idx = rng.choice(len(df), sizes["dsprites_pool"], replace=False)
        df = df.iloc[idx]
        images = [dsprites_image(c) for c in df["image"]]
        y = df[["label_x_position", "label_y_position"]].to_numpy().astype(np.float32)
        check_positions(images, y)
        return {"images": images, "y": y, "is_test": np.zeros(len(df), bool), "index": idx}
    if name == "cifar100full":  # sanity row: the official 50k/10k split, nothing subsampled
        name, sizes = "cifar100", {}
    images, ys, test, index = [], [], [], []
    for split in ("train", "test"):
        df = read_split(name, split)
        col = "fine_label" if name == "cifar100" else "label"
        labels = df[col].to_numpy()
        n = sizes.get(f"{name}_{split}")
        idx = stratified(labels, n, seed=0)
        imcol = "img" if name == "cifar100" else "image"
        images += [decode(df[imcol].iloc[i]).convert("RGB") for i in idx]
        ys.append(labels[idx])
        test.append(np.full(len(idx), split == "test"))
        index.append(idx)
    return {"images": images, "y": np.concatenate(ys), "is_test": np.concatenate(test),
            "index": np.concatenate(index)}


def check_positions(images, y):
    """The x label must follow the pixel centroid column and y the row; fail loudly otherwise."""
    cents = []
    for im in images[:2000]:
        rows, cols = np.nonzero(np.asarray(im) > 127)
        assert len(rows) > 0, "empty dSprites image"
        cents.append((cols.mean(), rows.mean()))
    cents = np.array(cents)
    r = [np.corrcoef(cents[:, i], y[:2000, i])[0, 1] for i in range(2)]
    swapped = np.corrcoef(cents[:, 0], y[:2000, 1])[0, 1]
    slope = [np.polyfit(y[:2000, i], cents[:, i], 1)[0] for i in range(2)]
    print(f"dSprites label check: corr(x, col)={r[0]:.4f} corr(y, row)={r[1]:.4f} "
          f"corr(y, col)={swapped:.4f} pixels per index={slope[0]:.3f},{slope[1]:.3f}", flush=True)
    assert min(r) > 0.98 and abs(swapped) < 0.2


def to_224(name, im):
    """Square inputs are resized directly (nothing is cut); pets: short side 256, centre crop 224."""
    im = im.convert("RGB")
    if name != "pets":
        return im.resize((224, 224), Image.BICUBIC)
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - 224) // 2, (h - 224) // 2
    return im.crop((left, top, left + 224, top + 224))


def raw_pixels(name, images):
    """Low-resolution pixel vectors for the raw-pixel baseline."""
    if name == "dsprites":
        return np.stack([np.asarray(im, np.float32).ravel() / 255 for im in images])
    side = 32 if name.startswith("cifar100") else 64
    return np.stack([np.asarray(to_224(name, im).resize((side, side), Image.BILINEAR),
                                np.float32).ravel() / 255 for im in images])
