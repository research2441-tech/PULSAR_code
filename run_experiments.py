"""
run_experiments.py
Job queue for every experiment in the paper. Each job trains one model on one
subject-disjoint fold and writes subject-session metrics, beat-level lag pairs,
the training history and the weights. Jobs already completed are skipped, so the
queue can be split across workers:  python run_experiments.py <worker> <n_workers> [group ...]
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.stats as st
import torch

import data as Dm
import train as T

WORK = os.environ.get("PULSAR_WORK", "work")
CACHE = WORK
OUT = os.path.join(WORK, "runs")
os.makedirs(OUT, exist_ok=True)
FOLDS = Dm.subject_folds()


def split(f):
    test = FOLDS[f]
    rest = [s for g in range(len(FOLDS)) if g != f for s in FOLDS[g]]
    return test, rest[:5], rest[5:]


def jobs():
    J = []
    base = ["pulsar", "cascade", "unetlstm", "transformer", "dctmlp"]
    for f in range(5):
        for m in base:
            J.append(dict(group="main", id=f"main_{m}_f{f}_s0", model=m, fold=f, seed=0, cfg={}))
    for f in range(5):
        J.append(dict(group="oracle", id=f"oracle_cascade_f{f}_s0", model="cascade", fold=f, seed=0, cfg=dict(oracle=True)))
    abl = {"nocx": ("pulsar_nocx", {}), "nolag": ("pulsar_nolag", {}), "nosync": ("pulsar_nosync", {}),
           "l1loss": ("pulsar", dict(loss="l1")), "nopriors": ("pulsar", dict(lam_tv=0.0, lam_mono=0.0))}
    for f in range(5):
        for k, (m, c) in abl.items():
            J.append(dict(group="abl", id=f"abl_{k}_f{f}_s0", model=m, fold=f, seed=0, cfg=c))
    for f in range(3):
        for K in (4, 8):
            J.append(dict(group="sensK", id=f"sensK{K}_pulsar_f{f}_s0", model="pulsar", fold=f, seed=0, cfg=dict(K=K)))
        for w in (1, 6):
            J.append(dict(group="sensW", id=f"sensW{w}_pulsar_f{f}_s0", model="pulsar", fold=f, seed=0, cfg=dict(band=w)))
    for f in range(5):
        for m in ("pulsar", "cascade"):
            J.append(dict(group="offset", id=f"offset120_{m}_f{f}_s0", model=m, fold=f, seed=0, cfg=dict(extra_offset=0.12)))
    for f in range(3):
        for m in ("unetlstm", "cascade"):
            J.append(dict(group="losstransfer", id=f"sdtwloss_{m}_f{f}_s0", model=m, fold=f, seed=0, cfg=dict(baseline_sdtw=True)))
    for s in (1,):
        for f in range(5):
            for m in ("pulsar", "cascade"):
                J.append(dict(group="seeds", id=f"main_{m}_f{f}_s{s}", model=m, fold=f, seed=s, cfg={}))
    return J


def run_job(j, threads=1):
    path = os.path.join(OUT, j["id"])
    if os.path.exists(path + "_metrics.csv"):
        return "skip"
    test, val, tr = split(j["fold"])
    cfg = dict(threads=threads, seed=j["seed"], **j["cfg"])
    t0 = time.time()
    model, info = T.train_model(j["model"], tr, val, CACHE, cfg)
    rows, lags = [], []
    t1 = time.time()
    for s in test:
        r, l = T.evaluate_subject(model, j["model"], s, CACHE, info["cfg"])
        rows += r
        for x in l:
            lags += x
    infer_s = (time.time() - t1) / max(1, len(test))
    df = pd.DataFrame(rows)
    df["model"], df["fold"], df["seed"], df["job"] = j["model"], j["fold"], j["seed"], j["id"]
    if lags:
        pd.DataFrame(lags, columns=["sid", "session", "lag_est", "lag_true"]).to_csv(path + "_lags.csv", index=False)
    torch.save(model.state_dict(), path + "_model.pt")
    json.dump(dict(hist=info["hist"], train_time=info["train_time"], epochs=info["epochs_run"],
                   infer_s_per_subject=infer_s, params=sum(p.numel() for p in model.parameters()),
                   cfg={k: v for k, v in info["cfg"].items()}), open(path + "_info.json", "w"))
    df.to_csv(path + "_metrics.csv", index=False)
    return f"done {time.time() - t0:.0f}s"


def run_proxy():
    """Training-free band-pass proxy evaluated on all subjects."""
    from metrics import session_metrics
    rows = []
    for s in [x for f in FOLDS for x in f]:
        D = Dm.load_subject(CACHE, s, 16)
        for ses in (0, 1):
            x, y, m = Dm.make_windows(D, Dm.T_OUT, sessions=(ses,))
            yh = []
            for q in x:
                p = T.radio_proxy(q)[-Dm.T_OUT:]
                p = (p - p.mean()) / (p.std() + 1e-8)
                if st.skew(p) < 0:
                    p = -p
                yh.append(p)
            yt = y[:, -Dm.T_OUT:]
            yt = (yt - yt.mean(1, keepdims=True)) / (yt.std(1, keepdims=True) + 1e-6)
            r = session_metrics(np.array(yh), yt, m[:, 1] + ses * Dm.SESSION)
            r.update(sid=s, session=ses, model="proxy", fold=[i for i, f in enumerate(FOLDS) if s in f][0], seed=0, job="main_proxy")
            rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "main_proxy_metrics.csv"), index=False)


def run_pooled(model_name, seed=0, epochs=10, threads=1):
    """Leaky protocol: window-level random 80/20 split over all subjects, non-overlapping 8-s windows
    with one noisy copy of each created BEFORE the split, as in the pooled Radio-PPG evaluation."""
    from metrics import session_metrics
    path = os.path.join(OUT, f"pooled_{model_name}_s{seed}")
    if os.path.exists(path + "_metrics.csv"):
        return "skip"
    rng = np.random.default_rng(seed)
    X, Y, M, S = [], [], [], []
    for s in [x for f in FOLDS for x in f]:
        D = Dm.load_subject(CACHE, s, 16)
        x, y, m = Dm.make_windows(D, Dm.T_OUT)
        X.append(x); Y.append(y); M.append(m); S += [s] * len(x)
    X, Y, M, S = np.concatenate(X), np.concatenate(Y), np.concatenate(M), np.array(S)
    noisy = np.empty_like(X)
    for a in range(0, len(X), 256):
        b = X[a:a + 256]
        nz = rng.standard_normal(b.shape, dtype=np.float32) + 1j * rng.standard_normal(b.shape, dtype=np.float32)
        noisy[a:a + 256] = b + (0.1 / np.sqrt(2)) * nz.astype(np.complex64)
    X2, Y2, M2, S2 = np.concatenate([X, noisy]), np.concatenate([Y, Y]), np.concatenate([M, M]), np.concatenate([S, S])
    perm = rng.permutation(len(X2))
    n_te = len(perm) // 5
    te, rest = perm[:n_te], perm[n_te:]
    n_va = len(rest) // 10
    va, tr = rest[:n_va], rest[n_va:]
    cfg = dict(threads=threads, seed=seed, epochs=epochs)
    model, info = T.train_model(model_name, None, None, CACHE, cfg, data=(X2[tr], Y2[tr], X2[va], Y2[va]))
    rows = []
    with torch.no_grad():
        for a in range(0, len(te), 256):
            idx = te[a:a + 256]
            xb = X2[idx]
            o = model(torch.from_numpy(xb.real.astype(np.float32)), torch.from_numpy(xb.imag.astype(np.float32)), Dm.T_OUT)
            yh = o["y"][:, -Dm.T_OUT:].numpy()
            yt = Y2[idx][:, -Dm.T_OUT:]
            yt = (yt - yt.mean(1, keepdims=True)) / (yt.std(1, keepdims=True) + 1e-6)
            for k, i in enumerate(idx):
                r = session_metrics(yh[k:k + 1], yt[k:k + 1], M2[i:i + 1, 1])
                r.update(sid=S2[i])
                rows.append(r)
    df = pd.DataFrame(rows)
    df["model"], df["job"] = model_name, f"pooled_{model_name}"
    df.to_csv(path + "_metrics.csv", index=False)
    json.dump(dict(train_time=info["train_time"], epochs=info["epochs_run"], n_train=len(tr), n_test=len(te)), open(path + "_info.json", "w"))
    return "done"


def run_window_level(job_id, model_name, fold, K=16):
    """Per-window metrics of a subject-disjoint model, scored exactly like run_pooled (for the optimism comparison)."""
    from metrics import session_metrics
    from models import build
    path = os.path.join(OUT, job_id)
    test, _, _ = split(fold)
    m = build(model_name, K, Dm.T_IN)
    m.load_state_dict(torch.load(path + "_model.pt"))
    m.eval()
    rows = []
    with torch.no_grad():
        for s in test:
            D = Dm.load_subject(CACHE, s, K)
            x, y, mm = Dm.make_windows(D, Dm.T_OUT)
            o = m(torch.from_numpy(x.real.astype(np.float32)), torch.from_numpy(x.imag.astype(np.float32)), Dm.T_OUT)
            yh = o["y"][:, -Dm.T_OUT:].numpy()
            yt = y[:, -Dm.T_OUT:]
            yt = (yt - yt.mean(1, keepdims=True)) / (yt.std(1, keepdims=True) + 1e-6)
            for k in range(len(x)):
                r = session_metrics(yh[k:k + 1], yt[k:k + 1], mm[k:k + 1, 1])
                r.update(sid=s)
                rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    w, n = int(sys.argv[1]), int(sys.argv[2])
    groups = set(sys.argv[3:]) if len(sys.argv) > 3 else None
    J = [j for j in jobs() if groups is None or j["group"] in groups]
    for i, j in enumerate(J):
        if i % n != w:
            continue
        print(j["id"], run_job(j), flush=True)
