"""
metrics.py
Waveform, fiducial-timing, heart-rate and lag metrics computed on stitched
test sessions. The reference is the recorded PPG; no alignment is applied.
"""
import numpy as np
import scipy.signal as ss
from radio_sim import ppg_feet

FS = 50


def window_wave_metrics(yh, y):
    r = np.corrcoef(yh, y)[0, 1]
    e = yh - y
    return r, np.mean(np.abs(e)), np.sqrt(np.mean(e ** 2))


def spectral_hr(x, fs=FS):
    f, p = ss.welch(x, fs, nperseg=min(len(x), 400), nfft=4096)
    m = (f >= 0.6) & (f <= 3.0)
    return 60 * f[m][np.argmax(p[m])]


def match_events(ref, est, tol):
    """Nearest-neighbour matching of event times; returns signed errors and match rate."""
    if len(ref) == 0:
        return np.array([]), np.nan
    if len(est) == 0:
        return np.array([]), 0.0
    errs = []
    for t in ref:
        j = np.argmin(np.abs(est - t))
        if abs(est[j] - t) <= tol:
            errs.append(est[j] - t)
    return np.array(errs), len(errs) / len(ref)


def session_metrics(yh_w, y_w, starts, tol=0.15):
    """yh_w, y_w: (n_win, T_OUT) z-scored windows; starts: absolute target starts (samples)."""
    rs, maes, rmses, hre = [], [], [], []
    fr, fe, pr, pe = [], [], [], []
    for yh, y, st in zip(yh_w, y_w, starts):
        r, a, b = window_wave_metrics(yh, y)
        rs.append(r); maes.append(a); rmses.append(b)
        hre.append(abs(spectral_hr(yh) - spectral_hr(y)))
        f_e, p_e = ppg_feet(yh, FS)
        f_r, p_r = ppg_feet(y, FS)
        fr += list(f_r + st / FS); fe += list(f_e + st / FS)
        pr += list(p_r + st / FS); pe += list(p_e + st / FS)
    fe_err, f_rate = match_events(np.array(fr), np.array(fe), tol)
    pe_err, p_rate = match_events(np.array(pr), np.array(pe), tol)
    return dict(r=np.nanmean(rs), mae=np.mean(maes), rmse=np.mean(rmses), hr_mae=np.mean(hre),
                foot_mae_ms=1000 * np.mean(np.abs(fe_err)) if len(fe_err) else np.nan, foot_rate=f_rate,
                peak_mae_ms=1000 * np.mean(np.abs(pe_err)) if len(pe_err) else np.nan, peak_rate=p_rate,
                foot_bias_ms=1000 * np.mean(fe_err) if len(fe_err) else np.nan)


def lag_estimates(e_w, tau_w, f0_w, starts, onsets, lags, ctx):
    """
    Per beat: locate the onset-intensity peak near the true mechanical onset and read the
    latent lag there (plus the analytic foot offset of the synthesised pulse).
    Returns arrays of (estimated lag, true lag, onset error) in seconds.
    """
    est, tru, oe = [], [], []
    for e, tau, f0, st in zip(e_w, tau_w, f0_w, starts):
        t0, t1 = st / FS, (st + len(e) - ctx) / FS
        sel = (onsets >= t0) & (onsets < t1) & np.isfinite(lags)
        for o, l in zip(onsets[sel], lags[sel]):
            c = int(round(o * FS)) - st + ctx
            a, b = max(0, c - 5), min(len(e), c + 10)
            if b <= a:
                continue
            k = a + int(np.argmax(e[a:b]))
            est.append(tau[k] + f0 + (k - c) / FS)
            tru.append(l)
            oe.append((k - c) / FS)
    return np.array(est), np.array(tru), np.array(oe)
