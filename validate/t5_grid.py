"""T5: reference grid with real training, B in {16, ..., 1024} x 3 activations (21 cached calls).

python validate/t5_grid.py [--quick]     (quick: smoke black box, max_epochs 3, min_epochs 0)
Writes results/t5_grid.json (used by T6, T7 and bo_surrogate.png) and results/t5_grid.md.
"""
import argparse
import json

import common

from automl import blackbox

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
bb = common.bb_settings(a.quick)

GRID_B = [16, 32, 64, 128, 256, 512, 1024]
ACTS = ("relu", "sigmoid", "tanh")
pts = []
for act in ACTS:
    for B in GRID_B:
        r = blackbox.evaluate(B, act, **bb)
        pts.append({"B": B, "act": act, "val_f1": r["value"], "best_epoch": r["best_epoch"],
                    "stop_epoch": r["stop_epoch"], "converged": r["converged"],
                    "diverged": r["diverged"]})
(common.RESULTS / "t5_grid.json").write_text(json.dumps({"settings": bb, "quick": a.quick,
                                                         "points": pts}, indent=1))

val = {(p["B"], p["act"]): p["val_f1"] for p in pts}
best_B = {act: max(GRID_B, key=lambda B: val[(B, act)]) for act in ACTS}
lowest_1024 = min(ACTS, key=lambda act: val[(1024, act)])
pa = all(B <= 128 for B in best_B.values())
pb = lowest_1024 == "sigmoid"
gmax = max(pts, key=lambda p: p["val_f1"])
measured = (f"(a) best grid B per act {best_B} [all <= 128: {pa}]; (b) lowest at B=1024: "
            f"{lowest_1024} ({', '.join(f'{act} {val[(1024, act)]:.4f}' for act in ACTS)}); "
            f"grid max {gmax['val_f1']:.4f} at ({gmax['B']}, {gmax['act']}); "
            f"non-converged {sum(not p['converged'] for p in pts)}/21, diverged "
            f"{sum(p['diverged'] for p in pts)}/21")
common.report("T5", "reference grid 7 B x 3 activations with real training",
              "(a) best grid B <= 128 for every activation; (b) sigmoid lowest val F1 at B = 1024",
              measured, pa and pb, quick=a.quick, settings=bb)

rows = ["| B | " + " | ".join(ACTS) + " |", "|---|---|---|---|"]
for B in GRID_B:
    cells = []
    for act in ACTS:
        p = next(p for p in pts if p["B"] == B and p["act"] == act)
        cells.append(f"{p['val_f1']:.4f} (best {p['best_epoch']}, stop {p['stop_epoch']}"
                     f"{'' if p['converged'] else ', not conv.'}{', DIVERGED' if p['diverged'] else ''})")
    rows.append(f"| {B} | " + " | ".join(cells) + " |")
rows += ["", f"Val macro-F1 at the best epoch; settings {bb}; calls {blackbox.stats['calls']}, "
         f"unique trainings {blackbox.stats['trainings']}"]
(common.RESULTS / "t5_grid.md").write_text("\n".join(rows) + "\n")
