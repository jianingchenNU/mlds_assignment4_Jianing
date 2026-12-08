"""T6: seed noise. GA choice, BO choice and T5 grid best retrained with seeds 1..5 (search used 0).

python validate/t6_seed_noise.py [--quick]     (needs T5 and both selections)
sigma = pooled std over seeds 1..5 (sqrt of the mean of per-config variances, ddof 1).
The GA vs BO difference uses the means over seeds 1..5, which carry no selection bias.
"""
import argparse
import json

import common
import numpy as np

from automl import blackbox

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
bb = common.bb_settings(a.quick)

sel = common.load_selected()
grid = json.loads((common.RESULTS / "t5_grid.json").read_text())
common.check_settings(grid["settings"], bb, "t5_grid.json")
for m in ("ga", "bo"):
    common.check_settings(sel[m]["settings"], bb, f"selected.json[{m}]")
gbest = max(grid["points"], key=lambda p: p["val_f1"])
configs = {"ga": (sel["ga"]["B"], sel["ga"]["act"]), "bo": (sel["bo"]["B"], sel["bo"]["act"]),
           "grid": (gbest["B"], gbest["act"])}

seeds = range(1, 6)
v0, vs = {}, {}
for k, (B, act) in configs.items():
    v0[k] = blackbox.evaluate(B, act, seed=0, **bb)["value"]
    vs[k] = np.array([blackbox.evaluate(B, act, seed=s, **bb)["value"] for s in seeds])
# Identical configs (e.g. GA = BO) would count twice in the pooled std; pool unique ones.
uniq = {c: k for k, c in configs.items()}
sigma = float(np.sqrt(np.mean([vs[k].var(ddof=1) for k in uniq.values()])))

pa = sigma < 0.01
curse = {k: v0[k] - vs[k].mean() for k in ("ga", "bo")}
pb = all(c <= 2 * sigma for c in curse.values())
gmax = gbest["val_f1"]
pc = all(v0[k] >= gmax - 2 * sigma for k in ("ga", "bo"))
diff = vs["ga"].mean() - vs["bo"].mean()
measured = (f"(a) pooled sigma {sigma:.4f} [<0.01: {pa}]; (b) seed0 - mean(1..5): ga {curse['ga']:+.4f}, "
            f"bo {curse['bo']:+.4f} vs 2 sigma {2 * sigma:.4f} [{pb}]; (c) ga {v0['ga']:.4f}, bo "
            f"{v0['bo']:.4f} vs grid max - 2 sigma {gmax - 2 * sigma:.4f} [{pc}]; GA - BO seed mean "
            f"{diff:+.4f} ({'>' if abs(diff) > 2 * sigma else '<='} 2 sigma)")
common.report("T6", "seed noise of the chosen configurations (seeds 1..5)",
              "(a) sigma < 0.01; (b) seed0 - mean(1..5) <= 2 sigma per choice; "
              "(c) GA, BO >= T5 grid max - 2 sigma; GA vs BO difference reported",
              measured, pa and pb and pc, quick=a.quick, settings=bb, sigma=sigma)

rows = ["| choice | B | act | seed 0 | seeds 1..5 | mean 1..5 | std 1..5 |", "|---|---|---|---|---|---|---|"]
for k, (B, act) in configs.items():
    rows.append(f"| {k} | {B} | {act} | {v0[k]:.4f} | {', '.join(f'{x:.4f}' for x in vs[k])} | "
                f"{vs[k].mean():.4f} | {vs[k].std(ddof=1):.4f} |")
rows += ["", f"Pooled sigma {sigma:.4f} over {len(uniq)} unique configs; settings {bb}"]
(common.RESULTS / "t6_seed_noise.md").write_text("\n".join(rows) + "\n")
