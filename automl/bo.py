"""Thin wrapper around bayes_opt with typed bounds (integer B, categorical activation)."""
import numpy as np
from bayes_opt import BayesianOptimization

BOUNDS = {"B": (16, 1024, int), "act": ("relu", "sigmoid", "tanh")}


def run(f, init_points=5, n_iter=25, random_state=0, verbose=2):
    # After rounding B the acquisition can propose a point already probed; allow it and
    # let the deterministic cache answer instead of raising.
    opt = BayesianOptimization(f, BOUNDS, random_state=random_state, verbose=verbose,
                               allow_duplicate_points=True)
    opt.maximize(init_points=init_points, n_iter=n_iter)
    return opt


def refit(res, random_state=0):
    """Refit the package's GP (same kernel, transform, normalization) on logged observations.

    random_state seeds the GP's hyperparameter optimizer; use the BO run's value so the
    refit is reproducible.
    """
    opt = BayesianOptimization(None, BOUNDS, random_state=random_state, verbose=0,
                               allow_duplicate_points=True)
    for r in res:
        opt.register(params=r["params"], target=r["target"])
    opt.acquisition_function._fit_gp(opt._gp, opt._space)
    return opt


def gp_predict(opt, Bs, act):
    X = np.array([opt._space.params_to_array({"B": int(B), "act": act}) for B in Bs])
    return opt._gp.predict(X, return_std=True)


def duplicates(res):
    """Number of probes whose (B, act) was already probed earlier in the same run."""
    seen, n = set(), 0
    for r in res:
        k = (int(r["params"]["B"]), r["params"]["act"])
        n += k in seen
        seen.add(k)
    return n
