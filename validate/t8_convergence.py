"""T8: is the convergence rule's value close to a much longer run's?

python validate/t8_convergence.py [--quick]
Full: default (patience 10, min_epochs 50, max_epochs 200) vs long (patience 50, min_epochs 50,
max_epochs 1000). Quick: smoke default vs long (patience 50, min_epochs 0, max_epochs 10).
Delta = long value - default value (>= 0: same seed, the long run replays the short one).
"""
import argparse

import common

from automl import blackbox

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
bb = common.bb_settings(a.quick)
long = common.LONG_QUICK if a.quick else common.LONG_FULL

sel = common.load_selected()
common.check_settings(sel["ga"]["settings"], bb, "selected.json[ga]")
configs = [(16, "relu"), (1024, "relu"), (1024, "sigmoid"), (sel["ga"]["B"], sel["ga"]["act"])]

rows, bad, nonconv = [], [], []
for B, act in dict.fromkeys(configs):  # GA choice may repeat a fixed config
    d = blackbox.evaluate(B, act, **bb)
    lg = blackbox.evaluate(B, act, **long)
    delta = lg["value"] - d["value"]
    rows.append((B, act, d, lg, delta))
    if d["converged"] and abs(delta) > 0.005:
        bad.append((B, act, delta))
    if not d["converged"]:
        nonconv.append(f"({B}, {act}) delta {delta:+.4f}")

n_conv = sum(r[2]["converged"] for r in rows)
passed = None if n_conv == 0 else not bad  # no converged config: criterion never checked
measured = (f"{len(rows)} configs; converged with |delta| > 0.005: "
            f"{[f'({B}, {act}) {x:+.4f}' for B, act, x in bad]}; "
            f"converged {sum(r[2]['converged'] for r in rows)}/{len(rows)}; "
            f"not converged (listed): {nonconv}")
common.report("T8", "default stopping rule vs a long run",
              "|delta F1| <= 0.005 for every config with converged = True; "
              "non-converged configs listed with delta",
              measured, passed, quick=a.quick, settings=bb, long=long)

out = ["| B | act | default value | best / stop | converged | long value | best / stop | delta |",
       "|---|---|---|---|---|---|---|---|"]
for B, act, d, lg, delta in rows:
    out.append(f"| {B} | {act} | {d['value']:.4f} | {d['best_epoch']} / {d['stop_epoch']} | "
               f"{d['converged']} | {lg['value']:.4f} | {lg['best_epoch']} / {lg['stop_epoch']} | "
               f"{delta:+.4f} |")
out += ["", f"default {bb}; long {long}"]
(common.RESULTS / "t8_convergence.md").write_text("\n".join(out) + "\n")
