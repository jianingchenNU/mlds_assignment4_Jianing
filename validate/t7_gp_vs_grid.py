"""T7: does the BO surrogate, refit on all real observations, predict the T5 grid?

python validate/t7_gp_vs_grid.py [--quick]     (needs T5 and runs/bo/res.json)

Kernel diagnostics (reported, no threshold; added before any full run). The package's GP is
isotropic on [B raw in 16..1024, one-hot activation]. Two activations at the same B are
sqrt(2) apart, so with a fitted length scale of about 70 (seen on f_syn with 30 points)
their kernel correlation is close to 1 and the GP barely separates activations. A very
short length scale (1e-05 with 4 smoke points) instead makes every unprobed B revert to
the mean. Both limit how well the surrogate can rank the grid, so the fitted kernel, its
length scale and the cross-activation correlation are printed next to the result.
"""
import argparse
import json

import common
import numpy as np
from scipy.stats import spearmanr

from automl import bo

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
bb = common.bb_settings(a.quick)

grid = json.loads((common.RESULTS / "t5_grid.json").read_text())
common.check_settings(grid["settings"], bb, "t5_grid.json")
common.check_settings(common.load_selected()["bo"]["settings"], bb, "selected.json[bo]")
res = json.loads((common.ROOT / "runs" / "bo" / "res.json").read_text())

opt = bo.refit(res)
pts = grid["points"]
m = np.array([bo.gp_predict(opt, [p["B"]], p["act"])[0][0] for p in pts])
sd = np.array([bo.gp_predict(opt, [p["B"]], p["act"])[1][0] for p in pts])
y = np.array([p["val_f1"] for p in pts])
rho = spearmanr(m, y).statistic
inside = np.mean(np.abs(y - m) <= 2 * sd)
passed = bool(rho >= 0.6 and inside >= 0.7)

kern = opt._gp.kernel_
ls = float(np.atleast_1d(kern.get_params()["length_scale"])[0])
xa = opt._space.params_to_array({"B": 128, "act": "relu"})[None]
corr = {}
for act in ("sigmoid", "tanh"):
    xb = opt._space.params_to_array({"B": 128, "act": act})[None]
    corr[act] = float(kern(xa, xb)[0, 0] / np.sqrt(kern(xa)[0, 0] * kern(xb)[0, 0]))

measured = (f"{len(res)} observations, {len(pts)} grid points; Spearman rho {rho:.3f} [>=0.6: "
            f"{rho >= 0.6}]; inside mean +- 2 sd {inside:.0%} [>=70%: {inside >= 0.7}]; "
            f"kernel {kern}; length scale {ls:.4g}; corr(relu, sigmoid) {corr['sigmoid']:.4f}, "
            f"corr(relu, tanh) {corr['tanh']:.4f} at B=128")
common.report("T7", "GP refit on all BO observations predicts the T5 grid",
              "Spearman rho >= 0.6; >= 70% of grid points inside GP mean +- 2 sd; "
              "kernel diagnostics reported, no threshold",
              measured, passed, quick=a.quick, settings=bb, length_scale=ls, act_corr=corr)

f, ax = common.fig()
colors = {"relu": "C0", "sigmoid": "C1", "tanh": "C2"}
for act in colors:
    idx = [i for i, p in enumerate(pts) if p["act"] == act]
    ax.errorbar(y[idx], m[idx], yerr=2 * sd[idx], fmt="o", ms=3, capsize=2, color=colors[act], label=act)
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set(xlabel="measured val F1 (T5 grid)", ylabel="GP mean +- 2 sd", xlim=(0, 1), ylim=(0, 1),
       title=f"GP vs grid: Spearman rho {rho:.2f}, {inside:.0%} inside band")
ax.legend(fontsize=7)
common.save_fig(f, "t7_gp_vs_grid.png")
