"""T1: roulette-wheel selection matches its probabilities; selection pressure raw vs windowed.

python validate/t1_roulette.py [--log runs/ga/log.jsonl] [--quick]

Pass = (a) and (b). Part (c) is descriptive only: with k members at the maximum,
s = mu * max p <= mu / k, and raw s <= f_max / f_min, so a threshold on s would test
arithmetic, not the operator (thresholds dropped before any full run). The behavioral
evidence for windowing is T3(c). T1 counts only on the full GA log.
"""
import argparse

import common
import numpy as np
from scipy.stats import chisquare

from automl import ga

ap = argparse.ArgumentParser()
ap.add_argument("--log", default=common.GA_LOG)
ap.add_argument("--quick", action="store_true", help="same as full; 1e5 draws take < 1 s")
a = ap.parse_args()

log = common.read_ga_log(a.log)
rng = np.random.default_rng(0)
N = 100_000
mu = log[0]["mu"]

# (a) real gen-0 fitness vector, with the scaling the GA run used
f0 = [ind["fitness"] for ind in log[0]["pop"]]
p0 = ga.roulette_probs(f0, log[0]["scaling"])
obs = np.bincount(ga.roulette(rng, p0, N), minlength=mu)
pa = chisquare(obs, N * p0).pvalue

# (b) all-equal fitness -> uniform, both scalings
pb = {}
for sc in ("window", "raw"):
    pe = ga.roulette_probs(np.full(mu, 0.9), sc)
    pb[sc] = chisquare(np.bincount(ga.roulette(rng, pe, N), minlength=mu), N / mu).pvalue

# (c) selection pressure s = mu * max p per generation, and its bound mu / k
s_raw, s_win, bound = [], [], []
for rec in log:
    f = np.array([ind["fitness"] for ind in rec["pop"]])
    s_raw.append(float(mu * ga.roulette_probs(f, "raw").max()))
    s_win.append(float(mu * ga.roulette_probs(f, "window").max()))
    bound.append(mu / int((f == f.max()).sum()))


def mmm(x):
    return f"min {np.min(x):.3f} median {np.median(x):.3f} max {np.max(x):.3f}"


passed = pa > 0.01 and min(pb.values()) > 0.01
measured = (f"(a) chi2 p={pa:.3f} (min expected count {N * p0.min():.0f}); "
            f"(b) p window={pb['window']:.3f} raw={pb['raw']:.3f}; "
            f"(c, no threshold) raw s {mmm(s_raw)}; window s {mmm(s_win)}; mu/k {mmm(bound)}")
common.report("T1", "roulette draws vs p_i, all-equal -> uniform; selection pressure raw vs window",
              "(a),(b) chi2 p > 0.01; (c) descriptive, no threshold",
              measured, passed, log=common.rel(a.log), s_raw=s_raw, s_window=s_win, bound_mu_over_k=bound)

f, ax = common.fig()
x = np.arange(mu)
ax.bar(x - 0.2, obs / N, 0.4, label="observed share (1e5 draws)")
ax.bar(x + 0.2, p0, 0.4, label="p_i")
ax.set(xlabel="gen-0 member", ylabel="selection probability", title="Roulette draws on gen-0 fitness")
ax.legend(fontsize=7)
common.save_fig(f, "t1_roulette.png")

f, ax = common.fig()
g = [rec["gen"] for rec in log]
ax.plot(g, s_raw, "o-", ms=3, label="raw s")
ax.plot(g, s_win, "s-", ms=3, label="windowed s")
ax.plot(g, bound, "k--", lw=1, label="bound mu/k")
ax.set(xlabel="generation", ylabel="s = mu * max p", title="Selection pressure per generation")
ax.legend(fontsize=7)
common.save_fig(f, "t1_pressure.png")
