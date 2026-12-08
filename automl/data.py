"""Data loading, preprocessing and the fixed stratified 80/20 split."""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RUNS = ROOT / "runs"
SPLIT = RUNS / "split.npz"


def _prep(X, name):
    X = X.reshape(len(X), -1).astype(np.float32)
    assert X.shape[1] == 784 and X.min() >= 0 and X.max() <= 1, (name, X.shape)
    before = X.mean()
    # The raw images have a white background (train: mean pixel 0.961, 88% of inputs
    # exactly 1). That pushes sigmoid/tanh hidden units toward saturation and would bias
    # the activation comparison. In A3, inverting raised round-5 val accuracy from 0.067 to 0.173.
    X = 1.0 - X
    print(f"{name}: inverted pixels, mean {before:.4f} -> {X.mean():.4f}, "
          f"share of inputs == 1 before {np.mean(X == 0):.4f}")
    return X


def _load(name):
    X = np.load(DATA / f"{name}_X.npy", allow_pickle=False)
    y = np.load(DATA / f"{name}_y.npy", allow_pickle=False).astype(np.int64)
    assert len(X) == len(y) and set(np.unique(y)) <= set(range(10))
    return _prep(X, name), y


@lru_cache(maxsize=1)
def load_train():
    return _load("train")


@lru_cache(maxsize=1)
def split_indices():
    """Stratified 80/20 split of train_X, seed 0, saved once and reused by GA, BO and tests."""
    _, y = load_train()
    if SPLIT.exists():
        s = np.load(SPLIT, allow_pickle=False)
        tr, va = s["train"], s["val"]
    else:
        tr, va = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=0)
        tr, va = np.sort(tr), np.sort(va)
        RUNS.mkdir(exist_ok=True)
        np.savez(SPLIT, train=tr, val=va)
    assert len(np.intersect1d(tr, va)) == 0 and len(tr) + len(va) == len(y)
    return tr, va


def get_split():
    X, y = load_train()
    tr, va = split_indices()
    return X[tr], y[tr], X[va], y[va]


def get_trainval():
    """Train + val union (all of train_X) for the final retrain."""
    return load_train()


test_loads = 0


def load_test():
    # Test isolation: only final.py may see test data, never the search or the tests.
    global test_loads
    assert Path(sys.argv[0]).name == "final.py", "test data may only be loaded by final.py"
    test_loads += 1
    return _load("test")
