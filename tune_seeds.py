"""Seeds 1 and 2 for the clean-frame guard weights that only had tuning seed 100.

  python tune_seeds.py          # run missing cells, then results/tune_seeds.csv

The other VICReg / SIGReg weights in the tuning grid already have seeds 0, 1, 2
on clean frames (results/e1_cells.csv and results/sweep.csv). The seed 100 files
in results/tune/ are read, never rewritten.
"""
import argparse
import csv
import json
import signal
import sys
import time
from pathlib import Path

import common as C
import e1_toy as E

HERE = Path(__file__).resolve().parent
CELLS = {"jepa_vicreg": [0.01, 0.03], "jepa_sigreg": [0.0001, 0.0003, 0.001, 0.3]}
NEW_SEEDS = [1, 2]
STEPS = 10000
KEYS = ["method", "weight", "seed", "steps", "rmse", "emb_std", "eff_rank",
        "pred_loss", "loss"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=str(HERE / "results"))
    p.add_argument("--pause", type=float, default=6.0)
    args = p.parse_args()
    out = Path(args.out)
    device = E.pick_device(args.device)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))   # releases the lock
    rows = []
    for method, weights in CELLS.items():
        for w in weights:
            rows.append(json.loads((out / "tune" / f"{method}_{w}.json").read_text()))
            for seed in NEW_SEEDS:
                path = out / "tune_seeds" / f"{method}_{w}_s{seed}.json"
                if not E.finished(path, STEPS, w):
                    with C.gpu_lock():
                        res = E.run_cell(method, "none", 0.0, seed, w, STEPS, device)
                    E.save(path, res)
                    time.sleep(args.pause)
                res = json.loads(path.read_text())
                print(f"{method} {w} s{seed} rmse={res['rmse']:.3f} "
                      f"std={res['emb_std']:.6f} loss={res['loss']:.6f}", flush=True)
                rows.append(res)
    with open(out / "tune_seeds.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, KEYS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
