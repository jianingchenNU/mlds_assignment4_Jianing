"""Full GA run on the real black box -> runs/ga/log.jsonl and results/selected.json["ga"].

Smoke:  python run_ga.py --mu 4 --lam 2 --G 2 --max_epochs 3 --min_epochs 0
"""
import argparse
import json
from pathlib import Path

import numpy as np

from automl import blackbox, ga

ROOT = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--mu", type=int, default=12)
ap.add_argument("--lam", type=int, default=4)
ap.add_argument("--G", type=int, default=15)
ap.add_argument("--pc", type=float, default=0.9)
ap.add_argument("--pm", type=float, default=1 / ga.L)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--scaling", choices=["window", "raw"], default="window")
ap.add_argument("--max_epochs", type=int, default=200)
ap.add_argument("--min_epochs", type=int, default=50)
ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", type=Path, default=ROOT / "runs" / "ga")
a = ap.parse_args()

bb = dict(patience=a.patience, min_epochs=a.min_epochs, max_epochs=a.max_epochs, device=a.device)
a.out.mkdir(parents=True, exist_ok=True)
logf = open(a.out / "log.jsonl", "w")


def on_gen(rec):
    rec["calls"], rec["trainings"] = blackbox.stats["calls"], blackbox.stats["trainings"]
    logf.write(json.dumps(rec) + "\n")
    logf.flush()
    fit = [ind["fitness"] for ind in rec["pop"]]
    print(f"gen {rec['gen']:2d}: mean {np.mean(fit):.4f} max {np.max(fit):.4f} "
          f"calls {rec['calls']} unique trainings {rec['trainings']}", flush=True)


log = ga.run(lambda B, act: blackbox.f(B, act, **bb), mu=a.mu, lam=a.lam, G=a.G, pc=a.pc,
             pm=a.pm, seed=a.seed, scaling=a.scaling, on_gen=on_gen)
logf.close()
calls, trainings = blackbox.stats["calls"], blackbox.stats["trainings"]

# Required output: best of the LAST generation (the best ever may have died of old age).
best = ga.best_of(log[-1])
ever = max((ind for rec in log for ind in rec["pop"]), key=lambda ind: ind["fitness"])
r = blackbox.evaluate(best["B"], best["act"], **bb)  # cache hit; counts taken above
sel = {"B": best["B"], "act": best["act"], "val_f1": best["fitness"], "id": best["id"],
       "genome": best["genome"], "best_epoch": r["best_epoch"], "stop_epoch": r["stop_epoch"],
       "converged": r["converged"], "best_ever": {k: ever[k] for k in ("id", "B", "act", "fitness")},
       "calls": calls, "unique_trainings": trainings, "settings": vars(a) | {"out": a.out.resolve().relative_to(ROOT).as_posix()}}
print(f"last-gen best: B={best['B']} act={best['act']} val F1 {best['fitness']:.4f} "
      f"(best ever {ever['fitness']:.4f}, id {ever['id']}); calls {calls}, unique trainings {trainings}")

sp = ROOT / "results" / "selected.json"
selected = json.loads(sp.read_text()) if sp.exists() else {}
selected["ga"] = sel
sp.write_text(json.dumps(selected, indent=2))
