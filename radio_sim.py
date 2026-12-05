"""
radio_sim.py
Semi-synthetic Radio-PPG benchmark built on real BIDMC recordings.

The PPG, ECG and impedance-respiration traces are real (BIDMC, PhysioNet).
Only the radio channel is simulated: chest displacement driven by the real
respiration trace and by cardiac mechanical events placed at ECG R-peak plus a
pre-ejection period (PEP) is reflected through a 5.23 GHz OFDM link with static
multipath, common phase noise, timing jitter, AGC drift and thermal noise.
Because the mechanical onset of every beat is known, the physiological
chest-to-periphery lag (PPG foot minus mechanical onset) is known per beat.
"""
import os
import numpy as np
import scipy.signal as ss
import wfdb

FS_RAW = 125          # BIDMC sampling rate (Hz)
FS_CSI = 100          # simulated CSI packet rate (Hz)
FS = 50               # working rate after decimation (Hz)
C0 = 3e8
FC = 5.23e9           # carrier, as in the Radio-PPG testbed
DF = 312.5e3          # OFDM subcarrier spacing (20 MHz / 64)
ACTIVE = np.array([k for k in range(-26, 27) if k != 0])   # 52 active subcarriers
N_STORE = 32          # subcarriers kept after sanitisation (evenly spaced)
SESSION_S = 240.0     # each 8-min record is split into two 4-min sessions


def _bp(x, lo, hi, fs, order=3):
    b, a = ss.butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return ss.filtfilt(b, a, x)


def _fill_nan(x):
    x = np.asarray(x, float).copy()
    bad = ~np.isfinite(x)
    if bad.any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def load_record(folder, rec):
    r = wfdb.rdrecord(os.path.join(folder, rec))
    names = [n.strip().rstrip(",") for n in r.sig_name]
    sig = {n: _fill_nan(r.p_signal[:, i]) for i, n in enumerate(names)}
    ecg = sig.get("II", sig.get("V", sig.get("AVR")))
    meta = {c.split(">:")[0].strip("<").strip(): c.split(">:")[1].strip()
            for c in " ".join(r.comments).replace("<", "|<").split("|") if ">:" in c}
    return sig["PLETH"], ecg, sig["RESP"], meta


def detect_rpeaks(ecg, fs=FS_RAW):
    """Energy-envelope QRS detector (Pan-Tompkins style) with peak refinement."""
    f = _bp(ecg, 5.0, 20.0, fs)
    env = np.convolve(np.gradient(f) ** 2, np.ones(int(0.12 * fs)) / int(0.12 * fs), mode="same")
    thr = 0.3 * np.percentile(env, 98)
    pk, _ = ss.find_peaks(env, height=thr, distance=int(0.3 * fs))
    w = int(0.08 * fs)
    ref = []
    for p in pk:
        a, b = max(0, p - w), min(len(f), p + w)
        ref.append(a + int(np.argmax(np.abs(f[a:b]))))
    return np.unique(np.array(ref))


def ppg_feet(y, fs):
    """Systolic peaks and intersecting-tangent foot times (seconds, sub-sample)."""
    dy = np.gradient(y) * fs
    pk, _ = ss.find_peaks(y, distance=int(0.33 * fs), prominence=0.3 * np.std(y))
    feet, peaks = [], []
    for p in pk:
        a = max(0, p - int(0.5 * fs))
        if p - a < 3:
            continue
        m = a + int(np.argmin(y[a:p]))
        if p - m < 2:
            continue
        u = m + int(np.argmax(dy[m:p]))
        if dy[u] <= 0:
            continue
        tf = u / fs - (y[u] - y[m]) / dy[u]
        tf = min(max(tf, m / fs), u / fs)
        feet.append(tf)
        peaks.append(p / fs)
    return np.array(feet), np.array(peaks)


def _shift(x, fs, delay_s):
    t = np.arange(len(x)) / fs
    return np.interp(t - delay_s, t, x, left=x[0], right=x[-1])


def simulate_subject(ppg, ecg, resp, sid, snr_db=None, motion_rate=None, rng_offset=0, offset_max=0.04):
    rng = np.random.default_rng(1000 + sid + rng_offset)
    rng_m = np.random.default_rng(5000 + sid)      # motion draws, independent of other factors
    rng_n = np.random.default_rng(9000 + sid)      # thermal-noise draws
    n_raw = len(ppg)
    dur = n_raw / FS_RAW
    # ---------- physiological timing from real ECG/PPG ----------
    rp = detect_rpeaks(ecg) / FS_RAW
    ppg_f = _bp(ppg, 0.5, 8.0, FS_RAW)
    feet, _ = ppg_feet(ppg_f, FS_RAW)
    rr = np.diff(rp)
    rr_mean = np.median(rr) if len(rr) else 0.8
    pep_s = rng.uniform(0.06, 0.12)
    rr_b = np.r_[rr, rr_mean]
    pep = pep_s * (1 + 0.15 * (rr_b / rr_mean - 1)) + rng.normal(0, 0.004, len(rp))
    onset = rp + pep
    # subject-adaptive beat association: the modal R-to-foot interval anchors the match
    diffs = (feet[None, :] - rp[:, None]).ravel()
    diffs = diffs[(diffs > 0.1) & (diffs < 0.9)]
    hist, edges = np.histogram(diffs, bins=np.arange(0.1, 0.905, 0.01))
    pat0 = edges[np.argmax(hist)] + 0.005
    lag = np.full(len(rp), np.nan)
    for b, r in enumerate(rp):
        tol = min(0.15, 0.35 * rr_b[b])
        j = int(np.argmin(np.abs(feet - (r + pat0)))) if len(feet) else 0
        if len(feet) and abs(feet[j] - (r + pat0)) < tol:
            lag[b] = feet[j] - onset[b]
    # ---------- chest displacement ----------
    t = np.arange(int(dur * FS_CSI)) / FS_CSI
    rs = np.interp(t, np.arange(n_raw) / FS_RAW, _bp(resp, 0.05, 1.0, FS_RAW))
    lo, hi = np.percentile(rs, [5, 95])
    d_resp = rng.uniform(3e-3, 7e-3) * (rs - np.median(rs)) / max(hi - lo, 1e-9)
    th = rng.uniform(0.045, 0.065)
    th2 = th * rng.uniform(1.2, 1.5)
    rec_amp = rng.uniform(0.2, 0.45)

    def bump(u, s):
        u = np.clip(u, 0, None)
        return (u / s) ** 2 * np.exp(-u / s) / (4 * np.exp(-2))

    a_c = rng.uniform(0.15e-3, 0.4e-3)
    d_card = np.zeros_like(t)
    for o in onset:
        i0, i1 = int(o * FS_CSI), min(len(t), int((o + 1.2) * FS_CSI))
        if i0 >= len(t) or i1 <= 0:
            continue
        u = t[max(i0, 0):i1] - o
        amp = a_c * (1 + 0.1 * rng.normal())
        d_card[max(i0, 0):i1] += amp * (bump(u, th) - rec_amp * bump(u - 0.25, th2))
    drift = np.cumsum(rng.normal(0, 1, len(t)))
    drift = ss.filtfilt(*ss.butter(2, 0.03 / (FS_CSI / 2)), drift)
    drift = 0.8e-3 * drift / (np.std(drift) + 1e-12)
    d_mot = np.zeros_like(t)
    rate0 = rng.uniform(0.2, 0.8)
    rate = rate0 if motion_rate is None else motion_rate
    n_ev = rng_m.poisson(rate * dur / 60)
    for _ in range(n_ev):
        c, L = rng_m.uniform(0, dur), rng_m.uniform(1.0, 3.0)
        amp_m = rng_m.uniform(1e-3, 4e-3)
        i0, i1 = int(c * FS_CSI), min(len(t), int((c + L) * FS_CSI))
        if i1 - i0 < 10:
            continue
        burst = _bp(rng_m.normal(0, 1, i1 - i0 + 64), 0.5, 3.0, FS_CSI)[32:32 + i1 - i0]
        d_mot[i0:i1] += amp_m * burst / (np.std(burst) + 1e-12) * np.hanning(i1 - i0)
    d = d_resp + d_card + drift + d_mot
    # ---------- OFDM channel frequency response ----------
    fk = FC + ACTIVE * DF
    R0 = rng.uniform(0.6, 1.4)
    P = rng.integers(6, 11)
    tau_p = np.r_[3e-9, 2 * R0 / C0 + rng.exponential(25e-9, P - 1)]
    pw = np.exp(-(tau_p - tau_p.min()) / 30e-9)
    a_p = np.sqrt(pw / 2) * (rng.normal(size=P) + 1j * rng.normal(size=P))
    a_p[0] *= 1.5
    H_static = (a_p[None, :] * np.exp(-2j * np.pi * fk[:, None] * tau_p[None, :])).sum(1)
    alpha = rng.uniform(0.2, 0.5) * np.sqrt(np.mean(np.abs(H_static) ** 2))
    H = H_static[:, None] + alpha * np.exp(-2j * np.pi * fk[:, None] * (2 * (R0 + d[None, :]) / C0))
    phi = 2 * np.pi * rng.uniform(-2, 2) * t + np.cumsum(rng.normal(0, 0.02, len(t)))
    eps = rng.normal(0, 1e-9, len(t))
    gain = np.exp(ss.filtfilt(*ss.butter(2, 0.1 / (FS_CSI / 2)), rng.normal(0, 0.3, len(t))))
    H = gain[None, :] * np.exp(1j * phi)[None, :] * np.exp(-2j * np.pi * ACTIVE[:, None] * DF * eps[None, :]) * H
    snr0 = rng.uniform(22, 32)
    snr = snr0 if snr_db is None else snr_db
    sig_p = np.mean(np.abs(H) ** 2)
    sn = np.sqrt(sig_p / 10 ** (snr / 10) / 2)
    H = H + sn * (rng_n.normal(size=H.shape) + 1j * rng_n.normal(size=H.shape))
    # ---------- reference-free sanitisation ----------
    keep = np.round(np.linspace(0, len(ACTIVE) - 1, N_STORE)).astype(int)
    Hk = H[keep]
    ref = Hk[N_STORE // 2]
    Q = Hk * np.conj(ref)[None, :] / (np.abs(ref)[None, :] + 1e-12)
    k = int(4 * FS_CSI)
    ker = np.ones(k) / k
    Qs = np.stack([np.convolve(q, ker, mode="same") for q in Q])
    Q = Q - Qs
    Qd = ss.decimate(Q.real, 2, axis=1, zero_phase=True) + 1j * ss.decimate(Q.imag, 2, axis=1, zero_phase=True)
    # ---------- reference PPG with per-session acquisition offset ----------
    n50 = Qd.shape[1]
    y = ss.resample_poly(ppg_f, 2, 5)[:n50]
    offs = rng.uniform(-1, 1, 2) * offset_max
    half = int(SESSION_S * FS)
    y = np.r_[_shift(y, FS, offs[0])[:half], _shift(y, FS, offs[1])[half:]]
    return dict(Q=Qd.astype(np.complex64), y=y.astype(np.float32), onset=onset.astype(np.float32),
                rpeak=rp.astype(np.float32), lag=lag.astype(np.float32), feet=feet.astype(np.float32),
                offsets=offs.astype(np.float32), pep_s=np.float32(pep_s), snr=np.float32(snr),
                R0=np.float32(R0), n_motion=np.int32(n_ev),
                d_card=ss.decimate(d_card, 2, zero_phase=True).astype(np.float32))
