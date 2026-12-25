"""E1 (methods x noise), E2 (collapse diagnostics) and E3 (shared background).

  python e1_toy.py time                 # time one cell per method
  python e1_toy.py tune                 # weight grid, no-noise case, seed 100
  python e1_toy.py grid                 # all cells; finished cells are skipped
  python e1_toy.py aggregate            # results/*.csv from the cell files
"""
import argparse
import copy
import csv
import json
import os
import platform
import signal
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import common as C

HERE = Path(__file__).resolve().parent
METHODS = ["pixel", "jepa_none", "jepa_ema", "jepa_vicreg", "jepa_sigreg"]
CONDITIONS = [("none", 0.0)] + [(m, a) for m in ("fresh", "frozen", "shared")
                                for a in (0.5, 1.0, 1.5)]
SEEDS = [0, 1, 2]
TUNE_SEED = 100
# the one tuned weight per method: EMA decay, VICReg weight, SIGReg lambda
TUNE_GRID = {
    "jepa_ema": [0.9, 0.95, 0.99, 0.996, 0.999],
    "jepa_vicreg": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
    "jepa_sigreg": [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3],
}
BATCH, LR = 256, 1e-3
N_PROBE, N_VAL, N_TEST = 8000, 2000, 4000


def pick_device(name):
    if name != "auto":
        return name
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def eval_sets(mode, alpha, seed, shared):
    """Held-out videos for probe train / val / test (CPU tensors)."""
    g = torch.Generator().manual_seed(50_000 + seed)
    return [C.sample_batch(n, mode, alpha, "cpu", generator=g, shared=shared)
            for n in (N_PROBE, N_VAL, N_TEST)]


@torch.no_grad()
def embed(encoder, x, device, mu, sd):
    return torch.cat([encoder((b.to(device) - mu) / sd).cpu() for b in x.split(1024)])


def evaluate(features, sets):
    """Probe position from features(x); also collapse diagnostics."""
    z = [features(s[0]) for s in sets]
    y = [s[3] for s in sets]
    pred, lam = C.ridge_probe(z[0], y[0], z[1], y[1], z[2])
    test_y = y[2].double()
    z_next = features(sets[2][1])      # same videos, later frame
    total_var = z[2].double().var(0).sum().item()
    change = (z_next - z[2]).double().pow(2).sum(1).mean().item() / 2
    return {
        "rmse": C.rmse_px(pred, test_y),
        "r2": C.r2(pred, test_y),
        "ridge_lambda": lam,
        "emb_std": C.mean_std(z[2]),
        "eff_rank": C.effective_rank(z[2]),
        "within_video_var_frac": change / total_var if total_var > 1e-12 else None,
    }


def train(method, mode, alpha, seed, weight, steps, device, shared, mu, sd,
          ln_target=False, pred_lr_mult=1.0, every=None, on_checkpoint=None):
    """ln_target and pred_lr_mult are EMA variants. on_checkpoint(step, enc)
    is called every `every` steps."""
    torch.manual_seed(seed)
    enc = C.Encoder().to(device)
    pred = C.Predictor().to(device)
    modules = [enc, pred]
    dec = target = None
    if method == "pixel":
        dec = C.Decoder().to(device)
        modules.append(dec)
    if method == "jepa_ema":
        target = copy.deepcopy(enc).requires_grad_(False)
    opt = torch.optim.Adam(
        [{"params": list(m.parameters()),
          "lr": LR * (pred_lr_mult if m is pred else 1.0)} for m in modules], lr=LR)
    torch.manual_seed(10_000 + seed)   # seeds the training data stream
    loss = pred_loss = None
    for step in range(1, steps + 1):
        x1, x2, a, _, _ = C.sample_batch(BATCH, mode, alpha, device, shared=shared)
        x1, x2 = (x1 - mu) / sd, (x2 - mu) / sd
        z1 = enc(x1)
        p = pred(z1, a)
        if method == "pixel":
            pred_loss = loss = F.mse_loss(dec(p), x2)
        elif method == "jepa_ema":
            with torch.no_grad():
                z2 = target(x2)
                if ln_target:
                    z2 = F.layer_norm(z2, z2.shape[1:])
            pred_loss = loss = F.mse_loss(p, z2)
        else:
            z2 = enc(x2)
            pred_loss = F.mse_loss(p, z2)
            loss = pred_loss
            if method == "jepa_vicreg":
                v1, c1 = C.vicreg_terms(z1)
                v2, c2 = C.vicreg_terms(z2)
                loss = loss + weight * ((v1 + v2) / 2 + (c1 + c2) / 2 / 25)
            elif method == "jepa_sigreg":
                loss = loss + weight * (C.sigreg(z1) + C.sigreg(z2)) / 2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if target is not None:
            with torch.no_grad():
                for t, s in zip(target.parameters(), enc.parameters()):
                    t.lerp_(s, 1 - weight)
        if on_checkpoint and step % every == 0:
            sync(device)
            on_checkpoint(step, enc)
    sync(device)
    return enc.eval(), target, pred_loss.item(), loss.item()


def run_cell(method, mode, alpha, seed, weight, steps, device):
    start = time.time()
    shared = C.shared_noise(seed)
    mu, sd = C.input_stats(mode, alpha, shared)
    sets = eval_sets(mode, alpha, seed, shared)
    enc, target, pred_loss, loss = train(
        method, mode, alpha, seed, weight, steps, device, shared, mu, sd)
    out = {"method": method, "mode": mode, "alpha": alpha, "seed": seed,
           "weight": weight, "steps": steps, "pred_loss": pred_loss, "loss": loss}
    out.update(evaluate(lambda x: embed(enc, x, device, mu, sd), sets))
    if target is not None:
        t = evaluate(lambda x: embed(target, x, device, mu, sd), sets)
        out["target_encoder_rmse"] = t["rmse"]
    out["seconds"] = round(time.time() - start, 1)
    return out


def run_baselines(mode, alpha, seed, device):
    shared = C.shared_noise(seed)
    mu, sd = C.input_stats(mode, alpha, shared)
    sets = eval_sets(mode, alpha, seed, shared)
    torch.manual_seed(seed)
    untrained = C.Encoder().to(device).eval()
    rows = []
    for name, feats in (("untrained", lambda x: embed(untrained, x, device, mu, sd)),
                        ("raw_pixels", lambda x: (x.flatten(1) - mu) / sd)):
        row = {"method": name, "mode": mode, "alpha": alpha, "seed": seed}
        row.update(evaluate(feats, sets))
        rows.append(row)
    y_train, y_test = sets[0][3], sets[2][3].double()
    guess = y_train.double().mean(0).expand_as(y_test)
    rows.append({"method": "mean_position", "mode": mode, "alpha": alpha,
                 "seed": seed, "rmse": C.rmse_px(guess, y_test),
                 "r2": C.r2(guess, y_test)})
    found = C.matched_filter(sets[2][0]).double()
    rows.append({"method": "matched_filter", "mode": mode, "alpha": alpha,
                 "seed": seed, "rmse": C.rmse_px(found, y_test),
                 "r2": C.r2(found, y_test)})
    return rows


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def finished(path, steps, weight):
    """True if the cell exists and was made with these settings; an existing
    cell with other settings stops the run instead of being reused."""
    if not path.exists():
        return False
    old = json.loads(path.read_text())
    if (old["steps"], old["weight"]) != (steps, weight):
        sys.exit(f"{path.name} has steps={old['steps']} weight={old['weight']}, "
                 f"wanted steps={steps} weight={weight}; move it or use another --out")
    return True


def environment(device, steps):
    return {"torch": torch.__version__, "python": platform.python_version(),
            "system": platform.system(), "release": platform.mac_ver()[0] or platform.release(),
            "machine": platform.machine(), "device": device, "steps": steps,
            "batch": BATCH, "lr": LR, "emb_dim": C.EMB_DIM, "seeds": SEEDS,
            "tune_seed": TUNE_SEED, "probe_train_val_test": [N_PROBE, N_VAL, N_TEST]}


def tune(args, device, out):
    for method, grid in TUNE_GRID.items():
        for w in grid:
            path = out / "tune" / f"{method}_{w}.json"
            if finished(path, args.steps, w):
                continue
            with C.gpu_lock():
                res = run_cell(method, "none", 0.0, TUNE_SEED, w, args.steps, device)
            save(path, res)
            print(method, w, f"rmse={res['rmse']:.3f} std={res['emb_std']:.3f} "
                  f"rank={res['eff_rank']:.1f} {res['seconds']}s", flush=True)
            time.sleep(args.pause)
    chosen = {}
    for method, grid in TUNE_GRID.items():
        res = [json.loads((out / "tune" / f"{method}_{w}.json").read_text()) for w in grid]
        chosen[method] = min(res, key=lambda r: r["rmse"])["weight"]
    save(out / "chosen_weights.json", chosen)
    print("chosen", chosen, flush=True)


def grid(args, device, out):
    chosen = json.loads((out / "chosen_weights.json").read_text())
    save(out / "environment.json", environment(device, args.steps))
    for seed in SEEDS:
        for mode, alpha in CONDITIONS:
            path = out / "cells" / f"baselines_{mode}_{alpha}_s{seed}.json"
            if not path.exists():
                with C.gpu_lock():
                    rows = run_baselines(mode, alpha, seed, device)
                save(path, rows)
            # sanity cells first, so that they can be read early
            for method in sorted(args.methods, key=lambda m: m != "jepa_vicreg"):
                path = out / "cells" / f"{method}_{mode}_{alpha}_s{seed}.json"
                if finished(path, args.steps, chosen.get(method)):
                    continue
                with C.gpu_lock():
                    res = run_cell(method, mode, alpha, seed, chosen.get(method),
                                   args.steps, device)
                save(path, res)
                print(f"{method} {mode} {alpha} s{seed} rmse={res['rmse']:.3f} "
                      f"std={res['emb_std']:.3f} rank={res['eff_rank']:.1f} "
                      f"{res['seconds']}s", flush=True)
                time.sleep(args.pause)
    aggregate(out)
    print("DONE", flush=True)


def aggregate(out):
    rows = []
    for path in sorted((out / "cells").glob("*.json")):
        data = json.loads(path.read_text())
        rows.extend(data if isinstance(data, list) else [data])
    keys = ["method", "mode", "alpha", "seed", "weight", "steps", "rmse", "r2",
            "emb_std", "eff_rank", "within_video_var_frac", "pred_loss",
            "target_encoder_rmse", "ridge_lambda", "seconds"]
    with open(out / "e1_cells.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    groups = {}
    for r in rows:
        groups.setdefault((r["method"], r["mode"], r["alpha"]), []).append(r)
    metrics = ["rmse", "r2", "emb_std", "eff_rank", "within_video_var_frac",
               "target_encoder_rmse"]
    header = ["method", "mode", "alpha", "n_seeds"] + [
        f"{m}_{s}" for m in metrics for s in ("mean", "min", "max")]
    with open(out / "e1_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for key, rs in sorted(groups.items()):
            line = list(key) + [len(rs)]
            for m in metrics:
                v = [r[m] for r in rs if r.get(m) is not None]
                line += ([round(statistics.fmean(v), 4), round(min(v), 4),
                          round(max(v), 4)] if v else ["", "", ""])
            w.writerow(line)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["time", "tune", "grid", "aggregate"])
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=str(HERE / "results"))
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--pause", type=float, default=6.0,
                   help="seconds to leave the GPU lock free between cells")
    args = p.parse_args()
    out = Path(args.out)
    device = pick_device(args.device)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))   # releases the lock
    if args.cmd == "time":
        with C.gpu_lock():
            for method in args.methods:
                weight = {"jepa_ema": 0.996, "jepa_vicreg": 1.0,
                          "jepa_sigreg": 0.03}.get(method)
                res = run_cell(method, "frozen", 1.0, TUNE_SEED, weight,
                               args.steps, device)
                print(device, method, args.steps, "steps", res["seconds"], "s", flush=True)
    elif args.cmd == "tune":
        tune(args, device, out)
    elif args.cmd == "grid":
        grid(args, device, out)
    else:
        aggregate(out)


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    main()
