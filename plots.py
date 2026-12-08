"""Required figures: GA fitness per generation and training F1 of both final retrains."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def save(f, name):
    f.tight_layout()
    f.savefig(RES / name, dpi=200)
    plt.close(f)
    print(f"wrote results/{name}")


log = [json.loads(line) for line in (ROOT / "runs" / "ga" / "log.jsonl").read_text().splitlines()]
g = [rec["gen"] for rec in log]
fit = [[i["fitness"] for i in rec["pop"]] for rec in log]
f, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(g, [np.mean(x) for x in fit], "o-", ms=3, label="average")
ax.plot(g, [np.max(x) for x in fit], "s-", ms=3, label="highest")
ax.set(xlabel="generation", ylabel="fitness (val macro-F1)", title="GA population fitness")
ax.set_xticks(g)
ax.legend()
save(f, "ga_fitness.png")

selected = json.loads((RES / "selected.json").read_text())
for m in ("ga", "bo"):
    s = selected[m]
    tf = s["final"]["train_f1"]
    f, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(np.arange(1, len(tf) + 1), tf, "o-", ms=3)
    ax.set(xlabel="epoch", ylabel="training macro-F1 (train + val)",
           title=f"{m.upper()} choice B={s['B']}, {s['act']}: final retrain")
    save(f, f"{m}_final_train_f1.png")
