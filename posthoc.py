"""
posthoc.py
Analyses that reuse the trained subject-disjoint models without retraining:
  1. delay fidelity: per beat, the delay between the true mechanical onset and the foot that the
     model synthesises, compared with the true lag (model-agnostic, all models);
  2. one-time enrollment calibration: a single per-subject time offset estimated on the first
     56 s of session 1 with the reference available, then applied to session 2, which is scored
     without any reference;
  3. PULSAR lag entropy as a window-level quality index (risk-coverage).
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

import data as Dm
from metrics import ppg_feet, session_metrics
from models import build

WORK = os.environ.get("PULSAR_WORK", "work")
OUT = os.path.join(WORK, "runs")
MODELS = ("pulsar", "cascade", "unetlstm", "transformer", "dctmlp")
N_ENROL = 7          # 7 windows x 8 s = 56 s of session 1


def outputs(job, model, sid, K=16, tag=""):
    net = build(model, K, Dm.T_IN)
    net.load_state_dict(torch.load(os.path.join(OUT, job + "_model.pt")))
    net.eval()
    D = Dm.load_subject(WORK, sid, K, tag)
    res = {}
    with torch.no_grad():
        for s in (0, 1):
            x, y, m = Dm.make_windows(D, Dm.T_OUT, sessions=(s,))
            o = net(torch.from_numpy(x.real.astype(np.float32)), torch.from_numpy(x.imag.astype(np.float32)), Dm.T_OUT)
            yh = o["y"][:, -Dm.T_OUT:].numpy()
            yt = y[:, -Dm.T_OUT:]
            yt = (yt - yt.mean(1, keepdims=True)) / (yt.std(1, keepdims=True) + 1e-6)
            ent = None
            if o.get("pi") is not None:
                pi = o["pi"][:, :, -Dm.T_OUT:].numpy()
                ent = (-(pi * np.log(pi + 1e-9)).sum(1)).mean(1)
            res[s] = dict(yh=yh, yt=yt, starts=m[:, 1] + s * Dm.SESSION, ent=ent)
    return res, D


def window_feet(yh, starts):
    f = []
    for w, st in zip(yh, starts):
        a, _ = ppg_feet(w, Dm.FS)
        f += list(a + st / Dm.FS)
    return np.array(sorted(f))


def delays(feet, onsets, lags, lo=0.15, hi=0.80):
    """For every beat with a valid true lag: synthesised foot inside [o+lo, o+hi] closest to o + median lag of the cohort window."""
    out = []
    for o, l in zip(onsets, lags):
        if not np.isfinite(l):
            continue
        c = feet[(feet >= o + lo) & (feet <= o + hi)]
        if len(c):
            out.append((o, c[0] - o, l))
    return np.array(out)


def shift_windows(yh, starts, dt):
    """Shift a stitched output by dt seconds (positive = later)."""
    flat = yh.reshape(-1)
    t = np.arange(len(flat)) / Dm.FS
    sh = np.interp(t - dt, t, flat, left=flat[0], right=flat[-1])
    return sh.reshape(yh.shape)


def run():
    folds = Dm.subject_folds()
    rows, beat_rows, ent_rows = [], [], []
    for model in MODELS:
        for f in range(5):
            job = f"main_{model}_f{f}_s0"
            if not os.path.exists(os.path.join(OUT, job + "_model.pt")):
                continue
            for sid in folds[f]:
                res, D = outputs(job, model, sid)
                on, lag = D["onset"], D["lag"]
                for s in (0, 1):
                    r = res[s]
                    fe = window_feet(r["yh"], r["starts"])
                    t0, t1 = r["starts"][0] / Dm.FS, (r["starts"][-1] + Dm.T_OUT) / Dm.FS
                    sel = (on >= t0) & (on < t1 - 0.8)
                    dl = delays(fe, on[sel], lag[sel])
                    for o, d, l in dl:
                        beat_rows.append((model, f, sid, s, o, d, l))
                    if model == "pulsar" and r["ent"] is not None:
                        for k in range(len(r["yh"])):
                            m1 = session_metrics(r["yh"][k:k + 1], r["yt"][k:k + 1], r["starts"][k:k + 1])
                            ent_rows.append((sid, s, k, r["ent"][k], m1["r"], m1["foot_mae_ms"], m1["foot_rate"]))
                # enrollment calibration on session 1, scored on session 2
                r0, r1 = res[0], res[1]
                ye, yr, se = r0["yh"][:N_ENROL], r0["yt"][:N_ENROL], r0["starts"][:N_ENROL]
                fs_e, fr_e = window_feet(ye, se), window_feet(yr, se)
                offs = []
                for t in fr_e:
                    if len(fs_e):
                        j = np.argmin(np.abs(fs_e - t))
                        if abs(fs_e[j] - t) < 0.30:
                            offs.append(t - fs_e[j])
                c = float(np.median(offs)) if offs else 0.0
                for cal, dt in (("none", 0.0), ("enrol", c)):
                    yh1 = shift_windows(r1["yh"], r1["starts"], dt) if dt else r1["yh"]
                    m = session_metrics(yh1, r1["yt"], r1["starts"])
                    fe = window_feet(yh1, r1["starts"])
                    t0, t1 = r1["starts"][0] / Dm.FS, (r1["starts"][-1] + Dm.T_OUT) / Dm.FS
                    sel = (on >= t0) & (on < t1 - 0.8)
                    dl = delays(fe, on[sel], lag[sel])
                    m.update(model=model, fold=f, sid=sid, calib=cal, offset_ms=1000 * dt,
                             delay_est=float(np.mean(dl[:, 1])) if len(dl) else np.nan,
                             delay_true=float(np.mean(dl[:, 2])) if len(dl) else np.nan)
                    rows.append(m)
            print(model, f, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "posthoc_calibration.csv"), index=False)
    pd.DataFrame(beat_rows, columns=["model", "fold", "sid", "session", "onset", "delay_est", "lag_true"]).to_csv(
        os.path.join(OUT, "posthoc_delays.csv"), index=False)
    pd.DataFrame(ent_rows, columns=["sid", "session", "win", "entropy", "r", "foot_mae_ms", "foot_rate"]).to_csv(
        os.path.join(OUT, "posthoc_entropy.csv"), index=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
