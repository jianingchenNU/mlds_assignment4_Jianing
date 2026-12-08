"""T4: the BO settings (init 5, iter 25, package defaults) on the synthetic landscape.

python validate/t4_bo_synthetic.py [--quick]     (quick: random_state 0..4 instead of 0..19)
"""
import argparse
import warnings

import common
import numpy as np

from automl import bo

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()

seeds = range(5 if a.quick else 20)
thr = 0.99 * common.F_STAR
best, dups, curves = [], [], []
with warnings.catch_warnings():
    # Printed once by run_bo.py into bo_progress.txt; 20 copies here add nothing.
    warnings.filterwarnings("ignore", message="Non-float parameters are experimental")
    for s in seeds:
        opt = bo.run(common.f_syn, random_state=s, verbose=0)
        t = [r["target"] for r in opt.res]
        best.append(max(t))
        curves.append(np.maximum.accumulate(t))
        dups.append(bo.duplicates(opt.res))
best = np.array(best)

# Random search reference, analytic: 30 independent draws, B uniform over the 1009
# integers 16..1024 and act uniform over 3 values (the distribution of BO's init points).
grid = [(B, act) for B in range(16, 1025) for act in common.A_SYN]
q = np.mean([common.f_syn(B, act) >= thr for B, act in grid])
rs = 1 - (1 - q) ** 30

rate = np.mean(best >= thr)
passed = rate >= 0.9
measured = (f"{len(seeds)} seeds; best >= 0.99 f* in {rate:.0%}; best min {best.min():.4f} "
            f"median {np.median(best):.4f}; duplicates per run {dups}; "
            f"random search (30 draws, analytic) {rs:.1%} (per-draw {q:.4f})")
common.report("T4", "BO (init 5, iter 25, UCB kappa 2.576) on f_syn",
              "best >= 0.99 f* in >= 90% of seeds; duplicates and random-search rate reported",
              measured, passed, seeds=len(seeds), quick=a.quick, duplicates=dups,
              best=best.tolist(), random_search_rate=rs)

f, ax = common.fig()
for c in curves:
    ax.plot(np.arange(1, len(c) + 1), c, color="C0", alpha=0.4, lw=1)
ax.axhline(common.F_STAR, color="k", ls="--", lw=1)
ax.axhline(thr, color="k", ls=":", lw=1)
ax.set(xlabel="probe", ylabel="best f_syn so far",
       title=f"BO on synthetic landscape ({len(seeds)} seeds; dashed f*, dotted 0.99 f*)")
common.save_fig(f, "t4_bo_synthetic.png")
