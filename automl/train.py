"""One training run: plain minibatch SGD with early stopping on val macro-F1."""
import math
import time

import numpy as np
import torch
from sklearn.metrics import f1_score

from automl.model import MLP


def macro_f1(y, p):
    # Fixed label set: a class that is never predicted scores 0 instead of being dropped.
    return f1_score(y, p, average="macro", labels=list(range(10)), zero_division=0)


def predict(model, X):
    model.eval()
    with torch.no_grad():
        p = model(X).argmax(1).cpu().numpy()
    model.train()
    return p


def fit(B, act, Xtr, ytr, Xva=None, yva=None, lr=0.05, patience=10, min_epochs=50,
        max_epochs=200, seed=0, min_delta=1e-3, device="cpu"):
    """Train with batch size B. With Xva=None (final retrain) run exactly max_epochs, no early stop.

    The value is the best val F1 over all epochs. Patience counts epochs since the last
    improvement of more than min_delta over the reference value. Stopping is allowed only
    from epoch min_epochs on: a flat start (e.g. B = 1024, sigmoid, 8 updates per epoch)
    would otherwise stop at epoch patience + 1 near the baseline and be logged as converged.
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    model = MLP(act).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    Xt, yt = torch.as_tensor(Xtr, device=device), torch.as_tensor(ytr, device=device)
    Xv = None if Xva is None else torch.as_tensor(Xva, device=device)
    n = len(yt)

    hist, best, best_epoch, ref, wait = [], -1.0, 0, -math.inf, 0
    diverged, converged = False, False
    for epoch in range(1, max_epochs + 1):
        perm = torch.randperm(n, generator=g).to(device)
        total = 0.0
        for i in range(0, n, B):  # last partial batch kept
            idx = perm[i:i + B]
            loss = loss_fn(model(Xt[idx]), yt[idx])
            if not torch.isfinite(loss):
                diverged = True
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if diverged:
            break
        row = {"epoch": epoch, "loss": total / n, "train_f1": macro_f1(ytr, predict(model, Xt))}
        if Xv is not None:
            row["val_f1"] = v = macro_f1(yva, predict(model, Xv))
            if v > best:
                best, best_epoch = v, epoch
            if v > ref + min_delta:
                ref, wait = v, 0
            else:
                wait += 1
        hist.append(row)
        if Xv is not None and wait >= patience and epoch >= min_epochs:
            converged = True
            break

    secs = time.perf_counter() - t0
    return {
        "B": int(B), "act": act, "value": 0.0 if diverged else best,
        "best_epoch": best_epoch, "stop_epoch": len(hist), "converged": converged,
        "diverged": diverged, "seconds": secs, "sec_per_epoch": secs / max(len(hist), 1),
        "history": hist, "model": model,
    }
