"""Hand-written GA: roulette parents, one-point crossover, mutation, age-based survivors."""
import numpy as np

ACTS = ("relu", "sigmoid", "tanh")
NB = 10          # bits for B
L = NB + 1       # plus one categorical locus for the activation


def decode(g):
    v = int("".join(str(int(b)) for b in g[:NB]), 2)  # MSB first, 0..1023
    # 1024 codes onto 1009 values: endpoints 16 and 1024 reachable, every B has 1 or 2 codes.
    # v * 1008 / 1023 is never exactly k + 0.5, so round() has no tie to break.
    return 16 + round(v * 1008 / 1023), ACTS[int(g[NB])]


def random_genome(rng):
    return [int(b) for b in rng.integers(0, 2, NB)] + [int(rng.integers(0, 3))]


def roulette_probs(f, scaling="window"):
    f = np.asarray(f, dtype=float)
    lo, hi = f.min(), f.max()
    if hi == lo:
        return np.full(len(f), 1 / len(f))
    if scaling == "raw":
        return f / f.sum()
    # Val F1 values crowd near 1, so raw proportions are almost uniform. The window removes
    # the common offset; the 1e-3 * range floor keeps the worst member selectable.
    w = f - lo + 1e-3 * (hi - lo)
    return w / w.sum()


def roulette(rng, p, size=None):
    return rng.choice(len(p), size=size, p=p)


def crossover(rng, p1, p2, pc):
    if rng.random() < pc:
        c = int(rng.integers(1, L))  # cut in 1..10
        return p1[:c] + p2[c:], p2[:c] + p1[c:], c
    return list(p1), list(p2), None


def mutate(rng, g, pm):
    g = list(g)
    for i in range(NB):
        if rng.random() < pm:
            g[i] = 1 - g[i]
    if rng.random() < pm:
        g[NB] = (g[NB] + int(rng.integers(1, 3))) % 3  # one of the other two activations
    return g


def run(f, mu=12, lam=4, G=15, pc=0.9, pm=1 / L, seed=0, scaling="window", on_gen=None):
    """Return one record per generation 0..G (the population after survivor selection).

    f(B, act) -> fitness. on_gen(record) is called after each generation (for logging).
    """
    assert lam % 2 == 0 and mu % lam == 0 and lam <= mu
    rng = np.random.default_rng(seed)
    next_id = 0

    def new(genome, born, parents=None, cut=None, pre=None, child=None, tie=0):
        nonlocal next_id
        B, act = decode(genome)
        ind = {"id": next_id, "genome": genome, "B": B, "act": act, "fitness": float(f(B, act)),
               "age": 0, "born": born, "parents": parents, "cut": cut, "child": child,
               "pre_mut": pre, "tie": tie}
        next_id += 1
        return ind

    # Gen 0 all have age 0; a seeded random tie order decides which of them leave first,
    # so after gen 0 every cohort of lam lives exactly mu / lam generations.
    ties = rng.permutation(mu)
    pop = [new(random_genome(rng), 0, tie=int(ties[i])) for i in range(mu)]
    log = []

    def record(g):
        rec = {"gen": g, "scaling": scaling, "mu": mu, "lam": lam,
               "pop": [dict(ind) for ind in pop]}
        log.append(rec)
        if on_gen:
            on_gen(rec)

    record(0)
    for g in range(1, G + 1):
        p = roulette_probs([ind["fitness"] for ind in pop], scaling)
        for ind in pop:
            ind["age"] += 1
        kids = []
        for _ in range(lam // 2):
            i, j = roulette(rng, p, size=2)
            a, b = pop[i], pop[j]
            c1, c2, cut = crossover(rng, a["genome"], b["genome"], pc)
            # child 0 = a[:cut] + b[cut:], child 1 = b[:cut] + a[cut:] (copies of a, b if no cut)
            for k, c in enumerate((c1, c2)):
                kids.append(new(mutate(rng, c, pm), g, parents=[a["id"], b["id"]], cut=cut,
                                pre=c, child=k, tie=next_id))
        # Age-based survivor selection: drop the lam oldest, no elitism.
        pop = sorted(pop + kids, key=lambda ind: (-ind["age"], ind["tie"]))[lam:]
        record(g)
    return log


def best_of(rec):
    """Best individual of a generation record (first by id on ties)."""
    return max(sorted(rec["pop"], key=lambda ind: ind["id"]), key=lambda ind: ind["fitness"])
