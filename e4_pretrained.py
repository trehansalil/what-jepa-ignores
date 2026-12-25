"""E4: linear probes on released I-JEPA, MAE and DINOv2 checkpoints, with baselines.

This compares released checkpoints, not training methods: pretraining data, model size and
patch size differ.

Stages: download, bench, extract, probe. Extraction caches features; GPU work is guarded by a
lock directory so that two jobs never share the GPU.
"""
import argparse
import contextlib
import csv
import gc
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(HERE / "hf"))

import torch  # noqa: E402

import e4_data  # noqa: E402
import e4_models  # noqa: E402
import e4_probe  # noqa: E402

SIZES = {"dsprites_pool": 15000, "pets_train": None, "pets_test": None,
         "cifar100_train": 10000, "cifar100_test": 5000}
DSPRITES_TRAIN = 10000
SEEDS = (0, 1, 2)
FEAT = HERE / "features"
RESULTS = HERE / "results"
LOCK = Path(os.environ.get("E4_GPU_LOCK", str(Path.home() / "jepa-gpu.lock")))


@contextlib.contextmanager
def gpu_lock(retry=120):
    while True:
        try:
            LOCK.mkdir()
            break
        except FileExistsError:
            print(time.strftime("%H:%M:%S"), "GPU lock busy, waiting", flush=True)
            time.sleep(retry)
    try:
        yield
    finally:
        gc.collect()
        torch.mps.empty_cache()
        LOCK.rmdir()


def stage_download(args):
    for name in args.models:
        print(e4_models.download(name) and name, "ok", flush=True)
    for name in args.datasets:
        for split in e4_data.DATASETS[name][2]:
            print(name, split, len(e4_data.read_split(name, split)), flush=True)


def stage_bench(args):
    data = e4_data.load("dsprites", {**SIZES, "dsprites_pool": 2000})
    for name in args.models:
        with gpu_lock():
            model = e4_models.build(name).to("mps")
            e4_models.extract(name, model, "dsprites", data["images"][:args.batch], "mps",
                              args.batch, True)
            t = time.time()
            n = 4 * args.batch
            e4_models.extract(name, model, "dsprites", data["images"][:n], "mps", args.batch, True)
            torch.mps.synchronize()
            print(f"BENCH {name}: {n / (time.time() - t):.1f} images/s", flush=True)
            del model


def stage_extract(args):
    FEAT.mkdir(exist_ok=True)
    for ds in args.datasets:
        todo = [m for m in args.models if not (FEAT / f"{m}__{ds}.npz").exists()]
        need_pixels = not (FEAT / f"pixels__{ds}.npz").exists()
        if not todo and not need_pixels:
            continue
        data = e4_data.load(ds, SIZES)
        np.savez(FEAT / f"labels__{ds}.npz", y=data["y"], is_test=data["is_test"],
                 index=data["index"])
        if need_pixels:
            np.savez(FEAT / f"pixels__{ds}.npz", pixels=e4_data.raw_pixels(ds, data["images"]))
        for name in todo:
            with gpu_lock():
                t = time.time()
                model = e4_models.build(name).to("mps")
                feats = e4_models.extract(name, model, ds, data["images"], "mps", args.batch,
                                          keep_grid=ds == "dsprites")
                del model
            secs = time.time() - t
            tmp = FEAT / f"tmp_{name}__{ds}.npz"
            np.savez(tmp, **feats)
            tmp.rename(FEAT / f"{name}__{ds}.npz")
            print(f"DONE {name} {ds}: {len(data['images'])} images in {secs:.0f}s", flush=True)


def stage_probe(args):
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "e4_probe.json"
    rows = json.loads(out.read_text()) if out.exists() else []
    done = {(r["dataset"], r["model"], r["feature"], r["seed"]) for r in rows}
    for ds in args.datasets:
        if not (FEAT / f"labels__{ds}.npz").exists():
            print("no features yet for", ds, flush=True)
            continue
        lab = np.load(FEAT / f"labels__{ds}.npz")
        for name in ["pixels", *args.models]:
            path = FEAT / f"{name}__{ds}.npz"
            if not path.exists():
                print("missing", path.name, flush=True)
                continue
            feats = np.load(path)
            for key in feats.files:
                x = feats[key].astype(np.float32)
                for seed in SEEDS if ds == "dsprites" else (0,):
                    if (ds, name, key, seed) in done:
                        continue
                    t = time.time()
                    if ds == "dsprites":
                        res = e4_probe.regress(x, lab["y"], seed, DSPRITES_TRAIN)
                    else:
                        res = e4_probe.classify(x, lab["y"], lab["is_test"], seed)
                    rows.append({"dataset": ds, "model": name, "feature": key, "seed": seed,
                                 "dim": x.shape[1], **res})
                    out.write_text(json.dumps(rows, indent=1))
                    print(f"PROBE {ds} {name} {key} seed{seed} "
                          f"{res.get('accuracy', res.get('r2')):.4f} reg={res['reg']} "
                          f"({time.time() - t:.0f}s)", flush=True)
    keys = sorted({k for r in rows for k in r})
    with open(RESULTS / "e4_probe.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    meta = {"sizes": SIZES, "dsprites_train": DSPRITES_TRAIN, "seeds": SEEDS,
            "torch": torch.__version__,
            "models": {k: {"repo": v[0], "revision": v[1]} for k, v in e4_models.MODELS.items()},
            "datasets": {k: {"repo": v[0], "revision": v[1]} for k, v in e4_data.DATASETS.items()}}
    (RESULTS / "e4_meta.json").write_text(json.dumps(meta, indent=1))


def main():
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(1))  # lets the lock be released
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["download", "bench", "extract", "probe"])
    p.add_argument("--models", nargs="+", default=e4_models.MAIN_MODELS)
    p.add_argument("--datasets", nargs="+", default=["cifar100", "pets", "dsprites"])
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()
    globals()[f"stage_{args.stage}"](args)


if __name__ == "__main__":
    main()
