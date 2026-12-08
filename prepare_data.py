"""Convert the course's object-dtype .npy pickles into plain numeric arrays.

Run once, isolated:  python -I prepare_data.py data data
Every pickle global is checked statically (pickletools) before anything is
unpickled, and unpickling uses an allow-list Unpickler, never allow_pickle=True.
"""
import argparse
import pickle
import pickletools
import site
import sys
from pathlib import Path

if not sys.flags.isolated:
    sys.exit("run with python -I")
# -I drops user site-packages; numpy lives there on the student laptop. Add only that dir.
site.addsitedir(site.getusersitepackages())

import numpy as np  # noqa: E402
import numpy._core.multiarray as ma  # noqa: E402

ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"): ma._reconstruct,
    ("numpy._core.multiarray", "_reconstruct"): ma._reconstruct,
    ("numpy", "ndarray"): np.ndarray,
    ("numpy", "dtype"): np.dtype,
    ("numpy.core.multiarray", "scalar"): ma.scalar,
    ("numpy._core.multiarray", "scalar"): ma.scalar,
    ("builtins", "dict"): dict,
    ("builtins", "list"): list,
}
STR_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING", "BINSTRING", "SHORT_BINSTRING"}
NO_PUSH = {"MEMOIZE", "PUT", "BINPUT", "LONG_BINPUT", "FRAME", "PROTO", "STOP"}


def payload(path):
    """Open the .npy and return (file positioned at the pickle payload, header)."""
    fh = open(path, "rb")
    v = np.lib.format.read_magic(fh)
    read = np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0
    shape, fortran, dtype = read(fh)
    return fh, (v, shape, fortran, dtype)


def scan_globals(fh):
    """List every class/function reference in the pickle without executing it.

    STACK_GLOBAL takes its names from the stack, so string pushes and memo
    get/put are tracked; a name that cannot be resolved statically is
    reported as '?', which fails the allow-list.
    """
    start = fh.tell()
    refs = []
    recent, memo = [], {}
    for op, arg, _ in pickletools.genops(fh):
        name = op.name
        if name in ("GLOBAL", "INST"):
            refs.append((name, *arg.split(" ", 1)))
        elif name == "STACK_GLOBAL":
            mod, cls = (recent[-2:] + [None, None])[:2] if len(recent) >= 2 else (None, None)
            refs.append((name, mod or "?", cls or "?"))
        elif name in ("EXT1", "EXT2", "EXT4"):
            refs.append((name, "?extension", str(arg)))
        if name == "MEMOIZE":
            memo[len(memo)] = recent[-1] if recent else None
        elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
            memo[arg] = recent[-1] if recent else None
        if name in STR_OPS:
            recent.append(arg)
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            recent.append(memo.get(arg))
        elif name not in NO_PUSH:
            recent.append(None)
    fh.seek(start)
    return refs


class AllowListUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"blocked global {module}.{name}")
        return ALLOWED[(module, name)]


def pool(clients):
    X, y = [], []
    for c in clients:
        assert isinstance(c, dict) and set(c) == {"images", "labels"}, type(c)
        X.append(np.asarray(c["images"]))
        y.append(np.asarray(c["labels"]))
    return np.concatenate(X), np.concatenate(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()

    files = {"train": a.inp / "train_data.npy", "test": a.inp / "test_data.npy"}
    bad = False
    for k, p in files.items():
        fh, hdr = payload(p)
        refs = scan_globals(fh)
        fh.close()
        print(f"{p.name}: npy v{hdr[0]} shape {hdr[1]} dtype {hdr[3]}")
        for op, mod, cls in sorted(set(refs)):
            ok = (mod, cls) in ALLOWED
            bad |= not ok
            print(f"  {op:12s} {mod}.{cls}  x{refs.count((op, mod, cls))}  {'ok' if ok else 'NOT ALLOWED'}")
    if bad:
        sys.exit("disallowed globals found; nothing was unpickled")

    raw = {}
    for k, p in files.items():
        fh, _ = payload(p)
        raw[k] = AllowListUnpickler(fh).load()
        fh.close()

    Xtr, ytr = pool(raw["train"])
    Xte, yte = pool([raw["test"][0]])
    print(f"before digit filter: train {len(ytr)}, test {len(yte)}, "
          f"label range train [{ytr.min()}, {ytr.max()}] test [{yte.min()}, {yte.max()}]")
    # LEAF label order: 0-9 digits, 10-35 uppercase, 36-61 lowercase
    mtr, mte = ytr < 10, yte < 10
    Xtr, ytr, Xte, yte = Xtr[mtr], ytr[mtr].astype(np.int64), Xte[mte], yte[mte].astype(np.int64)
    print(f"after digit filter:  train {len(ytr)}, test {len(yte)}")

    a.out.mkdir(parents=True, exist_ok=True)
    for name, arr in [("train_X", Xtr), ("train_y", ytr), ("test_X", Xte), ("test_y", yte)]:
        assert arr.dtype != object and np.issubdtype(arr.dtype, np.number), (name, arr.dtype)
        np.save(a.out / f"{name}.npy", arr, allow_pickle=False)

    # Report from the written files, loaded the way every later script will load them.
    d = {n: np.load(a.out / f"{n}.npy", allow_pickle=False) for n in ["train_X", "train_y", "test_X", "test_y"]}
    for n, arr in d.items():
        print(f"{n}: shape {arr.shape} dtype {arr.dtype}")
    for s in ["train", "test"]:
        print(f"{s} per-class counts: {np.bincount(d[s + '_y'], minlength=10).tolist()}")
    X = np.concatenate([d["train_X"], d["test_X"]]).reshape(-1, 28, 28)
    print(f"pixel range [{X.min()}, {X.max()}]")
    corners = np.concatenate([X[:, 0, 0], X[:, 0, -1], X[:, -1, 0], X[:, -1, -1]])
    vals, cnt = np.unique(corners, return_counts=True)
    print(f"background (mode of corner pixels): {vals[cnt.argmax()]} ({cnt.max() / len(corners):.1%} of corners)")
    c = np.bincount(d["test_y"], minlength=10)
    print(f"test majority class {c.argmax()}: share {c.max() / c.sum():.4f}")


if __name__ == "__main__":
    main()
