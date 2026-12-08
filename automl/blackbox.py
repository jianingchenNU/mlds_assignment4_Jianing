"""Black box f(B, act) = validation macro-F1 at convergence, cached on disk.

Seed is fixed, so f is deterministic and the cache returns exactly what a retrain would.
Smoke:  python -m automl.blackbox --B 16 --act relu --max_epochs 3 --min_epochs 0
"""
import argparse
import json

from automl.data import RUNS, get_split
from automl.train import fit

CACHE = RUNS / "cache.jsonl"
ACTS = ("relu", "sigmoid", "tanh")
stats = {"calls": 0, "trainings": 0}
_cache = None


def _key(B, act, seed, lr, patience, min_epochs, max_epochs):
    return json.dumps([B, act, seed, lr, patience, min_epochs, max_epochs])


def _load_cache():
    global _cache
    if _cache is None:
        _cache = {}
        if CACHE.exists():
            for line in CACHE.read_text().splitlines():
                r = json.loads(line)
                _cache[r["key"]] = r
    return _cache


def evaluate(B, act, seed=0, lr=0.05, patience=10, min_epochs=50, max_epochs=200, device="cpu"):
    """Full record for one configuration (from cache or a new training)."""
    assert B == int(B) and 16 <= B <= 1024 and act in ACTS, (B, act)
    B = int(B)
    cache = _load_cache()
    k = _key(B, act, seed, lr, patience, min_epochs, max_epochs)
    stats["calls"] += 1
    src = "cache"
    if k not in cache:
        Xtr, ytr, Xva, yva = get_split()
        r = fit(B, act, Xtr, ytr, Xva, yva, lr=lr, patience=patience,
                min_epochs=min_epochs, max_epochs=max_epochs, seed=seed, device=device)
        r.pop("model")
        r.update(key=k, seed=seed, lr=lr, patience=patience, min_epochs=min_epochs, max_epochs=max_epochs)
        RUNS.mkdir(exist_ok=True)
        with open(CACHE, "a") as fh:
            fh.write(json.dumps(r) + "\n")
        cache[k] = r
        stats["trainings"] += 1
        src = "train"
    r = cache[k]
    print(f"f(B={B:4d}, {act:7s}) = {r['value']:.4f}  [{src}] best_epoch {r['best_epoch']} "
          f"stop_epoch {r['stop_epoch']} converged {r['converged']} diverged {r['diverged']} "
          f"{r['seconds']:.1f}s ({r['sec_per_epoch']:.2f}s/epoch)", flush=True)
    return r


def f(B, act, **kw):
    return evaluate(B, act, **kw)["value"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, required=True)
    ap.add_argument("--act", choices=ACTS, required=True)
    ap.add_argument("--max_epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--min_epochs", type=int, default=50)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    evaluate(a.B, a.act, patience=a.patience, min_epochs=a.min_epochs, max_epochs=a.max_epochs,
             device=a.device)
    print(f"calls {stats['calls']}, unique trainings {stats['trainings']}")
