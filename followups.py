"""Follow-up runs on top of e1_toy.py (same data, models, probe and steps).

  python followups.py sweep      # other VICReg / SIGReg weights, frozen and no noise
  python followups.py longrun    # frozen 1.0 for 30k steps, probed every 5k
  python followups.py mechanism  # fresh 1.0, the contrast for longrun at 10k
  python followups.py variants   # EMA variants, fresh 1.0 / 1.5 and no noise
  python followups.py aggregate

longrun and mechanism also record what the embedding holds: retrieval of the
same video's next frame, and a linear read-out of the background pixels.
Finished runs are skipped.
"""
import argparse
import csv
import json
import signal
import statistics
import sys
import time
from pathlib import Path

import torch

import common as C
import e1_toy as E

HERE = Path(__file__).resolve().parent
STEPS = 10000
LONG_STEPS, EVERY = 30000, 5000
SWEEP = {"jepa_vicreg": [0.3, 1.0, 3.0], "jepa_sigreg": [0.01, 0.03, 0.1]}
MECH_METHODS = ["jepa_vicreg", "jepa_sigreg", "jepa_ema"]
# one change at a time from the main EMA run (decay 0.99, no LayerNorm, 1x)
VARIANTS = {
    "ema_ln_target": {"ln_target": True},
    "ema_decay_0.996": {"weight": 0.996},
    "ema_decay_0.999": {"weight": 0.999},
    "ema_pred_lr_10x": {"pred_lr_mult": 10.0},
}


def retrieval_accuracy(z1, z2):
    """Share of videos whose frame-t embedding has its own frame t+1 as the
    nearest neighbour (Euclidean, after standardising with z2 statistics)."""
    z1, z2 = z1.double(), z2.double()
    mean, std = z2.mean(0), z2.std(0).clamp_min(1e-8)
    a, b = (z1 - mean) / std, (z2 - mean) / std
    nearest = torch.cat([torch.cdist(chunk, b).argmin(1) for chunk in a.split(1000)])
    return (nearest == torch.arange(len(a))).double().mean().item()


def mechanism(features, sets):
    """Video identity and background read-out from the frame-t embedding.

    The background is the frame minus the rendered dot. A linear map from D
    dimensions to P independent pixels explains at most about D / P of their
    variance (128 / 1024 = 0.125), so read the R2 against that ceiling.
    """
    z = [features(s[0]) for s in sets]
    noise = [(s[0] - C.render(s[3])).flatten(1) for s in sets]
    pred, _ = C.ridge_probe(z[0], noise[0], z[1], noise[1], z[2])
    return {"retrieval_top1": retrieval_accuracy(z[2], features(sets[2][1])),
            "background_r2": C.r2(pred, noise[2].double())}


def run(method, mode, alpha, seed, weight, steps, device, with_mechanism=False,
        **variant):
    """Train one model; return a list of rows, one per probed step."""
    start = time.time()
    shared = C.shared_noise(seed)
    mu, sd = C.input_stats(mode, alpha, shared)
    sets = E.eval_sets(mode, alpha, seed, shared)
    rows = []

    def probe(step, enc):
        features = lambda x: E.embed(enc, x, device, mu, sd)
        row = {"method": method, "mode": mode, "alpha": alpha, "seed": seed,
               "weight": weight, "step": step}
        row.update(E.evaluate(features, sets))
        if with_mechanism:
            row.update(mechanism(features, sets))
        rows.append(row)

    every = EVERY if steps > STEPS else steps
    E.train(method, mode, alpha, seed, weight, steps, device, shared, mu, sd,
            every=every, on_checkpoint=probe, **variant)
    print(method, mode, alpha, f"s{seed} w={weight} rmse="
          + " ".join(f"{r['rmse']:.2f}" for r in rows),
          f"{time.time() - start:.0f}s", flush=True)
    return rows


def cell(args, path, settings, make):
    """Run one cell under the GPU lock unless it is already done."""
    if path.exists():
        old = json.loads(path.read_text())
        if old["settings"] != settings:
            sys.exit(f"{path.name} was made with {old['settings']}, wanted {settings}")
        return
    with C.gpu_lock():
        rows = make()
    E.save(path, {"settings": settings, "rows": rows})
    time.sleep(args.pause)


def sweep(args, device, out):
    for seed in E.SEEDS:
        for method, weights in SWEEP.items():
            for w in weights:
                for mode, alpha in (("none", 0.0), ("frozen", 0.5), ("frozen", 1.0)):
                    cell(args, out / "sweep" / f"{method}_{w}_{mode}_{alpha}_s{seed}.json",
                         {"steps": STEPS, "weight": w},
                         lambda: run(method, mode, alpha, seed, w, STEPS, device))


def longrun(args, device, out):
    chosen = json.loads((out / "chosen_weights.json").read_text())
    for seed in E.SEEDS:
        for method in MECH_METHODS:
            w = chosen[method]
            cell(args, out / "longrun" / f"{method}_frozen_1.0_s{seed}.json",
                 {"steps": LONG_STEPS, "weight": w},
                 lambda: run(method, "frozen", 1.0, seed, w, LONG_STEPS, device,
                             with_mechanism=True))


def mechanism_runs(args, device, out):
    chosen = json.loads((out / "chosen_weights.json").read_text())
    for seed in E.SEEDS:
        for method in MECH_METHODS:
            w = chosen[method]
            cell(args, out / "mechanism" / f"{method}_fresh_1.0_s{seed}.json",
                 {"steps": STEPS, "weight": w},
                 lambda: run(method, "fresh", 1.0, seed, w, STEPS, device,
                             with_mechanism=True))
        for mode in ("fresh", "frozen"):
            def untrained(mode=mode):
                shared = C.shared_noise(seed)
                mu, sd = C.input_stats(mode, 1.0, shared)
                sets = E.eval_sets(mode, 1.0, seed, shared)
                torch.manual_seed(seed)
                enc = C.Encoder().to(device).eval()
                features = lambda x: E.embed(enc, x, device, mu, sd)
                row = {"method": "untrained", "mode": mode, "alpha": 1.0,
                       "seed": seed, "step": 0}
                row.update(E.evaluate(features, sets))
                row.update(mechanism(features, sets))
                return [row]
            cell(args, out / "mechanism" / f"untrained_{mode}_1.0_s{seed}.json",
                 {"steps": 0, "weight": None}, untrained)


def variants(args, device, out):
    chosen = json.loads((out / "chosen_weights.json").read_text())
    for seed in E.SEEDS:
        for name, change in VARIANTS.items():
            change = dict(change)
            w = change.pop("weight", chosen["jepa_ema"])
            for mode, alpha in (("none", 0.0), ("fresh", 1.0), ("fresh", 1.5)):
                def make():
                    rows = run("jepa_ema", mode, alpha, seed, w, STEPS, device, **change)
                    for r in rows:
                        r["method"] = name
                    return rows
                cell(args, out / "variants" / f"{name}_{mode}_{alpha}_s{seed}.json",
                     {"steps": STEPS, "weight": w, **change}, make)


def aggregate(out):
    """One CSV per folder with every row, and a summary over seeds."""
    keys = ["method", "mode", "alpha", "seed", "weight", "step", "rmse", "r2",
            "emb_std", "eff_rank", "within_video_var_frac", "retrieval_top1",
            "background_r2", "ridge_lambda"]
    metrics = ["rmse", "emb_std", "eff_rank", "retrieval_top1", "background_r2"]
    for name in ("sweep", "longrun", "mechanism", "variants"):
        rows = [r for p in sorted((out / name).glob("*.json"))
                for r in json.loads(p.read_text())["rows"]]
        if not rows:
            continue
        with open(out / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        groups = {}
        for r in rows:
            groups.setdefault((r["method"], r["mode"], r["alpha"],
                               r.get("weight"), r["step"]), []).append(r)
        with open(out / f"{name}_summary.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["method", "mode", "alpha", "weight", "step", "n_seeds"]
                       + [f"{m}_{s}" for m in metrics for s in ("mean", "min", "max")])
            for key, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
                line = list(key) + [len(rs)]
                for m in metrics:
                    v = [r[m] for r in rs if r.get(m) is not None]
                    line += ([round(statistics.fmean(v), 4), round(min(v), 4),
                              round(max(v), 4)] if v else ["", "", ""])
                w.writerow(line)


def main():
    steps = {"sweep": sweep, "longrun": longrun, "mechanism": mechanism_runs,
             "variants": variants}
    p = argparse.ArgumentParser()
    p.add_argument("cmd", nargs="+", choices=[*steps, "aggregate"])
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=str(HERE / "results"))
    p.add_argument("--pause", type=float, default=6.0)
    args = p.parse_args()
    out = Path(args.out)
    device = E.pick_device(args.device)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))   # releases the lock
    for name in args.cmd:
        if name != "aggregate":
            steps[name](args, device, out)
        aggregate(out)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
