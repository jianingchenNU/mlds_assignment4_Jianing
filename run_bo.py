"""Full BO run on the real black box -> runs/bo/, results/bo_progress.txt, results/selected.json["bo"].

Smoke:  python run_bo.py --init 2 --iter 2 --max_epochs 3 --min_epochs 0
"""
import argparse
import json
import re
import sys
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from automl import blackbox, bo

ROOT = Path(__file__).resolve().parent
ANSI = re.compile(r"\x1b\[[0-9;]*m")

ap = argparse.ArgumentParser()
ap.add_argument("--init", type=int, default=5)
ap.add_argument("--iter", type=int, default=25)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_epochs", type=int, default=200)
ap.add_argument("--min_epochs", type=int, default=50)
ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", type=Path, default=ROOT / "runs" / "bo")
a = ap.parse_args()
bb = dict(patience=a.patience, min_epochs=a.min_epochs, max_epochs=a.max_epochs, device=a.device)


class Tee:
    """Console gets everything as is; the file gets it without ANSI color codes."""

    def __init__(self, console, fh):
        self.console, self.fh = console, fh

    def write(self, s):
        self.console.write(s)
        self.fh.write(ANSI.sub("", s))

    def flush(self):
        self.console.flush()
        self.fh.flush()


def one_line_warning(message, category, *args, **kw):
    # No file path or source line in the saved progress output, just the warning itself.
    sys.stderr.write(f"{category.__name__}: {message}\n")


def f(B, act):
    # Black-box log lines go to the console only, so bo_progress.txt holds just the
    # package's output (progress table and its warnings).
    with redirect_stdout(sys.__stdout__):
        return blackbox.f(B, act, **bb)


(ROOT / "results").mkdir(exist_ok=True)
a.out.mkdir(parents=True, exist_ok=True)
with open(ROOT / "results" / "bo_progress.txt", "w") as fh:
    with redirect_stdout(Tee(sys.stdout, fh)), redirect_stderr(Tee(sys.stderr, fh)), \
            warnings.catch_warnings():
        warnings.showwarning = one_line_warning
        opt = bo.run(f, init_points=a.init, n_iter=a.iter, random_state=a.seed)
calls, trainings = blackbox.stats["calls"], blackbox.stats["trainings"]
dups = bo.duplicates(opt.res)

res = [{"target": float(r["target"]), "params": {"B": int(r["params"]["B"]), "act": r["params"]["act"]}}
       for r in opt.res]
mx = {"target": float(opt.max["target"]),
      "params": {"B": int(opt.max["params"]["B"]), "act": opt.max["params"]["act"]}}
(a.out / "res.json").write_text(json.dumps(res, indent=1))
(a.out / "max.json").write_text(json.dumps(mx, indent=1))

r = blackbox.evaluate(mx["params"]["B"], mx["params"]["act"], **bb)  # cache hit; counts taken above
sel = {"B": mx["params"]["B"], "act": mx["params"]["act"], "val_f1": mx["target"],
       "best_epoch": r["best_epoch"], "stop_epoch": r["stop_epoch"], "converged": r["converged"],
       "duplicates": dups, "calls": calls, "unique_trainings": trainings,
       "settings": vars(a) | {"out": a.out.resolve().relative_to(ROOT).as_posix()}}
print(f"BO max: B={sel['B']} act={sel['act']} val F1 {sel['val_f1']:.4f}; "
      f"probes {len(res)}, duplicates {dups}, calls {calls}, unique trainings {trainings}")

sp = ROOT / "results" / "selected.json"
selected = json.loads(sp.read_text()) if sp.exists() else {}
selected["bo"] = sel
sp.write_text(json.dumps(selected, indent=2))
