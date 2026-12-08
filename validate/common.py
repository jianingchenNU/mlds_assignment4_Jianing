"""Shared helpers for the validation scripts."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # scripts run as `python validate/tX.py`

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS = ROOT / "results"
GA_LOG = ROOT / "runs" / "ga" / "log.jsonl"


def rel(p):
    """Repo-relative path for results files (no local directory in committed output)."""
    return Path(p).resolve().relative_to(ROOT).as_posix()
A_SYN = {"relu": 0.97, "tanh": 0.96, "sigmoid": 0.93}
F_STAR = 0.97


# Black-box settings of the full runs and of --quick (the smoke settings, so quick tests
# reuse the smoke GA/BO selections and cache).
BB_FULL = {"patience": 10, "min_epochs": 50, "max_epochs": 200}
BB_QUICK = {"patience": 10, "min_epochs": 0, "max_epochs": 3}
# T8 long run, full and quick
LONG_FULL = {"patience": 50, "min_epochs": 50, "max_epochs": 1000}
LONG_QUICK = {"patience": 50, "min_epochs": 0, "max_epochs": 10}


def bb_settings(quick):
    return BB_QUICK if quick else BB_FULL


def check_settings(settings, bb, what):
    """Fail loudly if an input (selection, grid) was made with other black-box settings."""
    got = {k: settings[k] for k in bb}
    assert got == bb, f"{what} was produced with {got}, this run uses {bb}"


def load_selected():
    return json.loads((RESULTS / "selected.json").read_text())


def f_syn(B, act):
    """Synthetic landscape with known optimum f* = 0.97 at (48, relu)."""
    return A_SYN[act] * max(0.0, 1 - 0.05 * (np.log2(B) - np.log2(48)) ** 2)


def read_ga_log(path=GA_LOG):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def fig():
    return plt.subplots(figsize=(6.4, 3.6))


def save_fig(f, name):
    RESULTS.mkdir(exist_ok=True)
    f.tight_layout()
    f.savefig(RESULTS / name, dpi=200)
    plt.close(f)


def report(tid, what, prediction, measured, passed, **extra):
    """Print the one result line and append the entry to results/summary.json.

    passed=None means INCONCLUSIVE: the pass condition ranged over an empty set, so it was
    never checked. Stored as "pass": null.
    """
    passed = None if passed is None else bool(passed)
    status = {True: "PASS", False: "FAIL", None: "INCONCLUSIVE"}[passed]
    print(f"{tid}: {status} | {measured}")
    p = RESULTS / "summary.json"
    s = json.loads(p.read_text()) if p.exists() else {}
    s[tid] = {"what": what, "prediction": prediction, "measured": measured, "pass": passed} | extra
    RESULTS.mkdir(exist_ok=True)
    p.write_text(json.dumps(s, indent=2))
