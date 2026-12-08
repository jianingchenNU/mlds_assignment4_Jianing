"""T2: crossover children, cut-point distribution, population size and age-based lifetimes.

python validate/t2_crossover_age.py [--log runs/ga/log.jsonl] [--quick]
"""
import argparse
from collections import Counter

import common
import numpy as np
from scipy.stats import chisquare

from automl import ga

ap = argparse.ArgumentParser()
ap.add_argument("--log", default=common.GA_LOG)
ap.add_argument("--quick", action="store_true", help="same as full; 1e5 draws take a few s")
a = ap.parse_args()

log = common.read_ga_log(a.log)
mu, lam, G = log[0]["mu"], log[0]["lam"], log[-1]["gen"]
life = mu // lam
ind = {i["id"]: i for rec in log for i in rec["pop"]}
present = {}
for rec in log:
    for i in rec["pop"]:
        present.setdefault(i["id"], []).append(rec["gen"])
pop_ids = {rec["gen"]: {i["id"] for i in rec["pop"]} for rec in log}

v = Counter()
n_kids = 0
for i in ind.values():
    if ga.decode(i["genome"]) != (i["B"], i["act"]):
        v["decode"] += 1
    if i["born"] == 0:
        continue
    n_kids += 1
    pa, pb = (ind[j]["genome"] for j in i["parents"])
    if not set(i["parents"]) <= pop_ids[i["born"] - 1]:
        v["parent not in previous population"] += 1
    c = i["cut"]
    if c is None:
        want = pa if i["child"] == 0 else pb
    else:
        want = pa[:c] + pb[c:] if i["child"] == 0 else pb[:c] + pa[c:]
    if i["pre_mut"] != want:
        v["child != parent prefix/suffix"] += 1
    gens = present[i["id"]]
    if gens != list(range(i["born"], min(i["born"] + life - 1, G) + 1)):
        v["lifetime"] += 1
for rec in log:
    if len(rec["pop"]) != mu:
        v["population size"] += 1
# gen 0: contiguous presence, exactly lam of them removed per generation 1..life
gone0 = Counter(max(present[j]) + 1 for j in pop_ids[0])
for j in pop_ids[0]:
    if present[j] != list(range(0, max(present[j]) + 1)):
        v["gen-0 lifetime"] += 1
for g in range(1, min(life, G) + 1):
    if gone0[g] != lam:
        v["gen-0 removals per gen"] += 1

rng = np.random.default_rng(0)
N = 100_000
p1, p2 = [0] * ga.L, [1] * ga.L
cuts = np.array([ga.crossover(rng, p1, p2, 1.0)[2] for _ in range(N)])
counts = np.bincount(cuts, minlength=ga.L)[1:]
pc = chisquare(counts, N / (ga.L - 1)).pvalue
out_of_range = int(((cuts < 1) | (cuts > ga.L - 1)).sum())

# Edge case evidence (not part of the pass rule): B decoding over all 1024 codes.
Bs = [ga.decode([int(b) for b in format(x, "010b")] + [0])[0] for x in range(1024)]
codes = Counter(Bs)
decode_info = (f"decode: 1024 codes -> {len(codes)} distinct B in [{min(Bs)}, {max(Bs)}], "
               f"codes per B in {sorted(set(codes.values()))}")

nv = sum(v.values()) + out_of_range
# No children in the log: the crossover and lifetime checks never ran.
passed = None if n_kids == 0 else (nv == 0 and pc > 0.01)
measured = (f"{nv} violations over {n_kids} children, {len(log)} gens (lifetime {life}); "
            f"cut chi2 p={pc:.3f}; {decode_info}")
common.report("T2", "children = parent prefix/suffix at cut; cuts uniform 1..10; population mu; "
              "lifetimes exactly mu/lam generations", "0 violations; chi2 p > 0.01",
              measured, passed, log=common.rel(a.log), violations=dict(v))

rows = ["| check | violations |", "|---|---|"]
for k in ["decode", "parent not in previous population", "child != parent prefix/suffix",
          "lifetime", "population size", "gen-0 lifetime", "gen-0 removals per gen"]:
    rows.append(f"| {k} | {v[k]} |")
rows.append(f"| cut outside 1..10 (1e5 draws) | {out_of_range} |")
rows += ["", f"Cut-point chi2 vs uniform: p = {pc:.3f}; counts {counts.tolist()}", "", decode_info,
         "", f"Log: {common.rel(a.log)}; mu={mu}, lam={lam}, G={G}, children checked: {n_kids}"]
(common.RESULTS / "t2_crossover_age.md").write_text("\n".join(rows) + "\n")
