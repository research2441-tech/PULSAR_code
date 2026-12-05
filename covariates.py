"""
covariates.py
Subject-level error analysis: Spearman correlation between each subject's mean
zero-lag r (main comparison, seed 0) and recording properties, Holm-adjusted
over all tests. Adds covar_rows / covar_raw to tables.json in OUTDIR.

Usage: python covariates.py OUTDIR
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import scipy.stats as st

import analyze as A
import data as Dm

MODELS = ("pulsar", "unetlstm", "cascade")
LABELS = {"snr_db": "Channel SNR (dB)", "n_motion": "Motion bursts per session", "card": "Cardiac chest displacement",
          "hr": "Heart rate", "lag_med_ms": "True chest-to-finger lag", "period": "Reference PPG periodicity"}


def periodicity(y, win=400):
    """Median over 8-s windows of the largest normalised autocorrelation at lags 0.4-1.5 s (50 Hz)."""
    out = []
    for s in range(0, len(y) - win, win):
        w = y[s:s + win] - y[s:s + win].mean()
        ac = np.correlate(w, w, "full")[win - 1:] / (np.dot(w, w) + 1e-9)
        out.append(ac[20:75].max())
    return float(np.median(out))


def holm(ps):
    ps = np.asarray(ps); order = np.argsort(ps); k = len(ps)
    adj = np.empty(k); run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (k - i) * ps[j])); adj[j] = run
    return adj


def main(outdir):
    work = os.path.dirname(A.OUT)
    scr = pd.read_csv(os.path.join(work, "subject_screen.csv")).set_index("sid")
    cov = []
    for sid in scr.index:
        if sid in Dm.EXCLUDE:
            continue
        D = np.load(os.path.join(work, f"bidmc{sid:02d}.npz"), allow_pickle=True)
        cov.append(dict(sid=sid, card=float(np.std(D["d_card"]) * 1000), period=periodicity(D["y"])))
    cov = pd.DataFrame(cov).set_index("sid").join(scr[["hr", "lag_med_ms", "snr_db", "n_motion"]])
    res = {m: A.load(f"main_{m}_f*_s0_metrics.csv").groupby("sid")[["r"]].mean().join(cov, how="inner") for m in MODELS}
    raw = [(c, m) + tuple(st.spearmanr(res[m][c], res[m].r)) for c in LABELS for m in MODELS]
    adj = holm([x[3] for x in raw])
    tab = {}
    for (c, m, rho, p), pa in zip(raw, adj):
        tab.setdefault(c, {})[m] = (float(rho), float(p), float(pa))
    rows = [[LABELS[c]] + [f"{tab[c][m][0]:+.2f} ({tab[c][m][1]:.3f})" for m in MODELS] for c in LABELS]
    fn = os.path.join(outdir, "tables.json")
    T = json.load(open(fn)) if os.path.exists(fn) else {}
    T.update(covar_rows=rows, covar_raw=tab, covar_min_holm=float(adj.min()), covar_n_tests=len(adj))
    json.dump(T, open(fn, "w"), indent=1)
    for r in rows:
        print(r)
    print("smallest Holm-adjusted p:", round(float(adj.min()), 3))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
