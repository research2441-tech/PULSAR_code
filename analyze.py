"""
analyze.py
Aggregates the run files into the statistics used in the paper. The unit of analysis is the
subject: metrics are averaged over each test subject's two sessions (and over seeds where a
group has several), then compared across the 52 subjects.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import scipy.stats as st

WORK = os.environ.get("PULSAR_WORK", "work")
OUT = os.path.join(WORK, "runs")
METRICS = ["r", "mae", "rmse", "foot_mae_ms", "foot_rate", "peak_mae_ms", "hr_mae"]
HIGHER = {"r": True, "foot_rate": True}


def load(pattern):
    fs = sorted(f for f in glob.glob(os.path.join(OUT, pattern)) if os.path.getsize(f) > 0)
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def per_subject(df, cols=METRICS):
    cols = [c for c in cols if c in df]
    return df.groupby("sid")[cols].mean()


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return np.percentile(m, [2.5, 97.5])


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def rank_biserial(a, b, higher_better):
    d = (a - b) if higher_better else (b - a)
    d = d[np.isfinite(d) & (d != 0)]
    r = st.rankdata(np.abs(d))
    wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return (wp - wm) / (wp + wm) if (wp + wm) > 0 else 0.0


def compare(ps_ref, ps_other, metrics=METRICS):
    out = {}
    for m in metrics:
        a, b = ps_ref[m], ps_other[m]
        j = a.index.intersection(b.index)
        a, b = a.loc[j].values, b.loc[j].values
        ok = np.isfinite(a) & np.isfinite(b)
        p = st.wilcoxon(a[ok], b[ok]).pvalue if ok.sum() > 5 else np.nan
        out[m] = dict(p=p, rrb=rank_biserial(a[ok], b[ok], HIGHER.get(m, False)), n=int(ok.sum()))
    return out


def icc31(x1, x2):
    X = np.c_[x1, x2]
    X = X[np.isfinite(X).all(1)]
    n, k = X.shape
    gm = X.mean()
    ms_s = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1)
    ms_r = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((X - gm) ** 2).sum() - (n - 1) * ms_s - (k - 1) * ms_r
    ms_e = sse / ((n - 1) * (k - 1))
    return (ms_s - ms_e) / (ms_s + (k - 1) * ms_e)


def summarize(ps, metrics=METRICS):
    row = {}
    for m in metrics:
        if m in ps:
            v = ps[m].values
            lo, hi = boot_ci(v)
            row[m] = (np.nanmean(v), np.nanstd(v), lo, hi)
    return row


def main_tables():
    res = {}
    groups = {"PULSAR": "main_pulsar_f*_s*", "Cascade U-Net": "main_cascade_f*_s*", "U-Net-BiLSTM": "main_unetlstm_f*_s0",
              "Patch transformer": "main_transformer_f*_s0", "DCT-MLP": "main_dctmlp_f*_s0", "Band-pass proxy": "main_proxy"}
    ps = {}
    for name, pat in groups.items():
        df = load(pat + "_metrics.csv")
        if len(df):
            ps[name] = per_subject(df)
            res[name] = summarize(ps[name])
    stats = {}
    if "PULSAR" in ps:
        names = [n for n in ps if n != "PULSAR"]
        for m in METRICS:
            raw = [compare(ps["PULSAR"], ps[n], [m])[m] for n in names]
            adj = holm([r["p"] for r in raw])
            for n, r, a in zip(names, raw, adj):
                stats.setdefault(n, {})[m] = dict(p=r["p"], p_holm=a, rrb=r["rrb"], n=r["n"])
    return res, stats, ps


def seed_spread():
    out = {}
    for m in ("pulsar", "cascade"):
        vals = []
        for s in (0, 1):
            df = load(f"main_{m}_f*_s{s}_metrics.csv")
            if len(df):
                vals.append(per_subject(df).mean())
        if len(vals) == 2:
            out[m] = pd.concat(vals, axis=1).T
    return out


def lag_analysis(pattern="main_pulsar_f*_s0"):
    L = load(pattern + "_lags.csv")
    if not len(L):
        return None
    L["err"] = L["lag_est"] - L["lag_true"]
    beat_mae = 1000 * L["err"].abs().mean()
    ses = L.groupby(["sid", "session"])[["lag_est", "lag_true"]].mean().reset_index()
    sub = ses.groupby("sid")[["lag_est", "lag_true"]].mean()
    r_sub = st.pearsonr(sub["lag_est"], sub["lag_true"])
    a = ses.pivot(index="sid", columns="session", values="lag_est")
    t = ses.pivot(index="sid", columns="session", values="lag_true")
    d = 1000 * (sub["lag_est"] - sub["lag_true"])
    within = []
    for sid, g in L.groupby("sid"):
        if len(g) > 20 and g["lag_true"].std() > 0:
            within.append(st.spearmanr(g["lag_est"], g["lag_true"]).correlation)
    return dict(beat_mae_ms=beat_mae, beat_median_ae_ms=1000 * L["err"].abs().median(), n_beats=len(L),
                subj_r=r_sub.statistic, subj_p=r_sub.pvalue, subj_mae_ms=d.abs().mean(),
                ba_bias_ms=d.mean(), ba_loa_ms=1.96 * d.std(ddof=1),
                icc_est=icc31(a[0].values, a[1].values), icc_true=icc31(t[0].values, t[1].values),
                within_rho_median=float(np.nanmedian(within)) if within else np.nan, sub=sub, ses=ses)


def collect_info(pattern):
    out = []
    for f in sorted(glob.glob(os.path.join(OUT, pattern + "_info.json"))):
        out.append(json.load(open(f)))
    return out
