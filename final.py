"""Retrain the chosen (B, act) on train + val and evaluate on test once.

python final.py --method ga|bo
The only file that loads test data. Selection is already fixed in results/selected.json;
nothing computed here is fed back into it.
"""
import argparse
import json
from pathlib import Path

import torch

from automl import data
from automl.train import fit, macro_f1, predict

ROOT = Path(__file__).resolve().parent
SP = ROOT / "results" / "selected.json"

ap = argparse.ArgumentParser()
ap.add_argument("--method", choices=["ga", "bo"], required=True)
ap.add_argument("--device", default="cpu")
a = ap.parse_args()

selected = json.loads(SP.read_text())
s = selected[a.method]
B, act, E = s["B"], s["act"], s["best_epoch"]
# No validation set here, so the length is fixed in advance: the best epoch of this
# configuration's search run (same seed and lr).
assert E >= 1, f"best_epoch {E}: search run diverged or never evaluated"
other = selected.get("bo" if a.method == "ga" else "ga")
if other and (other["B"], other["act"], other["best_epoch"]) == (B, act, E):
    print(f"GA and BO chose the same configuration (B={B}, {act}, {E} epochs): "
          f"identical final runs (same seed, data and length)")

X, y = data.get_trainval()
r = fit(B, act, X, y, Xva=None, max_epochs=E, seed=0, device=a.device)
assert not r["diverged"], "final retrain diverged"
train_f1 = [h["train_f1"] for h in r["history"]]
for h in r["history"]:
    print(f"epoch {h['epoch']:3d}  loss {h['loss']:.4f}  train F1 {h['train_f1']:.4f}")

Xte, yte = data.load_test()
test_f1 = macro_f1(yte, predict(r["model"], torch.as_tensor(Xte, device=a.device)))
assert data.test_loads == 1
print(f"{a.method}: B={B} act={act} epochs {E} (train+val, n={len(y)}) "
      f"final train F1 {train_f1[-1]:.4f}  test F1 {test_f1:.4f}  test loads {data.test_loads}")

s["final"] = {"epochs": E, "n_train": int(len(y)), "train_f1": train_f1, "test_f1": float(test_f1),
              "n_test": int(len(yte)), "seconds": r["seconds"], "test_loads": data.test_loads}
SP.write_text(json.dumps(selected, indent=2))
