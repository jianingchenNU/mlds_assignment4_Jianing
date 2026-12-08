"""T3: the GA code with the real settings on a synthetic landscape with a known optimum.

python validate/t3_ga_synthetic.py [--quick]     (quick: 20 seeds instead of 200)
"""
import argparse

import common
import numpy as np

from automl import ga

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()

seeds = range(20 if a.quick else 200)
mu, lam, G = 12, 4, 15
calls = mu + G * lam
thr = 0.95 * common.F_STAR

mean, best = {}, {}
for sc in ("window", "raw"):
    m, b = [], []
    for s in seeds:
        log = ga.run(common.f_syn, mu=mu, lam=lam, G=G, seed=s, scaling=sc)
        m.append([np.mean([i["fitness"] for i in rec["pop"]]) for rec in log])
        b.append(ga.best_of(log[-1])["fitness"])
    mean[sc], best[sc] = np.array(m), np.array(b)

# Random search reference: 72 genomes from the same distribution as gen 0.
rs = []
for s in seeds:
    rng = np.random.default_rng(10_000 + s)
    rs.append(max(common.f_syn(*ga.decode(ga.random_genome(rng))) for _ in range(calls)))
rs = np.array(rs)

a_win = np.mean(mean["window"][:, -1] > mean["window"][:, 0])
a_raw = np.mean(mean["raw"][:, -1] > mean["raw"][:, 0])
b_win = np.mean(best["window"] >= thr)
b_raw = np.mean(best["raw"] >= thr)
fin_win, fin_raw = mean["window"][:, -1].mean(), mean["raw"][:, -1].mean()
passed = a_win >= 0.95 and b_win >= 0.75 and fin_win > fin_raw
measured = (f"{len(seeds)} seeds; (a) window mean gen{G} > gen0 in {a_win:.1%} (raw {a_raw:.1%}); "
            f"(b) window last-gen best >= 0.95 f* in {b_win:.1%} (raw {b_raw:.1%}); "
            f"(c) final pop mean window {fin_win:.4f} vs raw {fin_raw:.4f}; "
            f"random search ({calls} draws) best >= 0.95 f* in {np.mean(rs >= thr):.1%}")
common.report("T3", "GA (mu 12, lam 4, G 15, pc 0.9, pm 1/11) on f_syn, window vs raw",
              "(a) window mean gen15 > gen0 in >= 95% of seeds; (b) window last-gen best >= 0.95 f* "
              "in >= 75%; (c) window final pop mean > raw (seed average); random search reported",
              measured, passed, seeds=len(seeds), quick=a.quick)

f, ax = common.fig()
g = np.arange(G + 1)
for sc in ("window", "raw"):
    ax.plot(g, mean[sc].mean(0), "o-", ms=3, label=f"{sc}: population mean")
ax.axhline(common.F_STAR, color="k", ls="--", lw=1, label="f*")
ax.set(xlabel="generation", ylabel="f_syn", title=f"GA on synthetic landscape ({len(seeds)} seeds)")
ax.legend(fontsize=7)
common.save_fig(f, "t3_ga_synthetic.png")
