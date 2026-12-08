"""Non-standard figures: GA lineage (life bars) and the BO surrogate per activation."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from automl import bo  # noqa: E402

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
ACTS = ("relu", "sigmoid", "tanh")
COLOR = dict(zip(ACTS, ("C0", "C1", "C2")))


def save(f, name):
    f.tight_layout()
    f.savefig(RES / name, dpi=200)
    plt.close(f)
    print(f"wrote results/{name}")


# GA lineage: one bar per individual from birth to death (= first generation it is absent).
log = [json.loads(line) for line in (ROOT / "runs" / "ga" / "log.jsonl").read_text().splitlines()]
G = log[-1]["gen"]
life = {}
for rec in log:
    for i in rec["pop"]:
        life.setdefault(i["id"], [i, rec["gen"], rec["gen"]])[2] = rec["gen"]
fits = [v[0]["fitness"] for v in life.values()]
lo, hi = min(fits), max(fits)
# Copies (same B, overlapping lifetimes) would draw on top of each other: put each in the
# first free lane at that B, and shift lane k up by a fixed step of k * STEP in log2(B).
STEP = 0.12
lanes = {}
f, ax = plt.subplots(figsize=(6.4, 3.6))
for i, born, last in sorted(life.values(), key=lambda v: (v[1], v[0]["id"])):
    ends = lanes.setdefault(i["B"], [])
    k = next((j for j, e in enumerate(ends) if e <= born), len(ends))
    if k == len(ends):
        ends.append(0)
    ends[k] = last + 1
    shade = 0.2 + 0.8 * ((i["fitness"] - lo) / (hi - lo) if hi > lo else 1.0)
    ax.hlines(i["B"] * 2 ** (k * STEP), born, last + 1, color=to_rgba(COLOR[i["act"]], shade), lw=3)
ax.set_yscale("log", base=2)
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
ax.set(xlabel="generation (bar = lifetime; darker = higher fitness)", ylabel="B (log2)",
       title="GA lineage: every individual's life span", xlim=(0, G + 1), ylim=(14, 1400))
ax.legend(handles=[Line2D([], [], color=COLOR[a], lw=4, label=a) for a in ACTS], fontsize=7,
          loc="upper left", bbox_to_anchor=(1.01, 1))
save(f, "ga_lineage.png")

# BO surrogate: package GP refit on all probes, mean +- 2 sd at every integer B per activation.
res = json.loads((ROOT / "runs" / "bo" / "res.json").read_text())
opt = bo.refit(res)
grid_path = RES / "t5_grid.json"
grid = json.loads(grid_path.read_text())["points"] if grid_path.exists() else []
if not grid:
    print("no results/t5_grid.json yet: grid overlay skipped")
Bs = np.arange(16, 1025)
print(f"GP kernel after refit: {opt._gp.kernel_}")
f, axes = plt.subplots(1, 3, figsize=(6.4, 3.6), sharey=True)
for ax, act in zip(axes, ACTS):
    m, sd = bo.gp_predict(opt, Bs, act)
    ax.plot(Bs, np.clip(m, 0, 1), color=COLOR[act], lw=1)
    ax.fill_between(Bs, np.clip(m - 2 * sd, 0, 1), np.clip(m + 2 * sd, 0, 1),
                    color=COLOR[act], alpha=0.2)
    for k, r in enumerate(res, 1):
        if r["params"]["act"] == act:
            ax.plot(r["params"]["B"], r["target"], "o", color=COLOR[act], ms=3)
            ax.annotate(str(k), (r["params"]["B"], r["target"]), fontsize=6,
                        xytext=(2, 2), textcoords="offset points")
    for p in grid:
        if p["act"] == act:
            ax.plot(p["B"], p["val_f1"], "kx", ms=4)
    ax.set_xscale("log", base=2)
    ax.set(title=act, xlabel="B (log2)", ylim=(0, 1))
axes[0].set_ylabel("val macro-F1 (GP mean +- 2 sd)")
f.suptitle("BO surrogate per activation; numbers = probe order, x = grid", fontsize=9)
save(f, "bo_surrogate.png")
