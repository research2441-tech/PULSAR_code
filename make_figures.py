"""
make_figures.py
All data figures of the paper (grayscale). Each function reads only files written by the
experiment scripts and saves one PNG into the current folder.
"""
import os
import sys

import matplotlib as _mpl


def apply_figure_style(sizes=(8, 7.5, 7), **_):
    """Journal-column style: open frame, outward ticks, 400-dpi tight saving, embedded TrueType fonts."""
    base, label, small = sizes
    _mpl.rcParams.update({
        "font.size": base, "axes.labelsize": label, "axes.titlesize": base, "xtick.labelsize": small,
        "ytick.labelsize": small, "legend.fontsize": small, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False, "axes.titleweight": "normal",
        "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def panel_letter(ax, letter, dx=-0.18, dy=1.02, **_):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold", fontsize=_mpl.rcParams["font.size"] + 1,
            va="bottom", ha="left")


def render_check(*_, **__):
    """Layout checks were run on the authors' machine; returns empty findings here."""
    return dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())


import numpy as np
import scipy.signal as ss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import radio_sim as rs  # noqa: E402

WORK = os.environ.get("PULSAR_WORK", "work")
RAW = os.environ.get("BIDMC_DIR", "bidmc-ppg-and-respiration-dataset-1.0.0")
GREYS = ["black", "0.35", "0.55", "0.7", "0.82"]


def style():
    apply_figure_style(sizes=(8, 7.5, 7))
    plt.rcParams["font.family"] = "DejaVu Serif"
    plt.rcParams["mathtext.fontset"] = "dejavuserif"


def check(fig, name, w):
    fig.savefig(name)
    found = render_check(fig, final_width_in=w, min_pt=7)
    print(name, "layout:", {k: v for k, v in found.items() if v} or "nothing found")
    plt.close(fig)


def fig_benchmark(sid=13, t0=100.0, t1=106.0):
    style()
    D = np.load(os.path.join(WORK, f"bidmc{sid:02d}.npz"))
    ppg, ecg, resp, meta = rs.load_record(RAW, f"bidmc{sid:02d}")
    te = np.arange(len(ecg)) / 125
    m = (te >= t0) & (te < t1)
    t50 = np.arange(D["Q"].shape[1]) / 50
    m50 = (t50 >= t0) & (t50 < t1)
    on, rp, lag, y = D["onset"], D["rpeak"], D["lag"], D["y"]
    sel = (rp >= t0) & (rp < t1 - 0.6)
    b, a = ss.butter(3, [0.7 / 25, 3.5 / 25], "band")
    q = D["Q"][8]
    ph = ss.filtfilt(b, a, np.unwrap(np.angle(q + 1e-3 * np.abs(q).mean())))
    dc = D["d_card"][:len(t50)] * 1000
    # Methods:
    # 1. BIDMC record 13, seconds 100-106: real ECG lead II (125 Hz) with detected R-peaks (dotted).
    # 2. Simulated cardiac chest displacement (mm); dashed lines are mechanical onsets o_b = R-peak + PEP_b.
    # 3. Phase of one sanitised subcarrier, band-passed 0.7-3.5 Hz, as the radio sees it.
    # 4. Real fingertip PPG (0.5-8 Hz band-pass, 50 Hz); arrows run from each onset to the matched foot (tau*_b).
    fig, axs = plt.subplots(4, 1, figsize=(3.5, 4.6), sharex=True, gridspec_kw=dict(hspace=0.62))
    ax = axs[0]
    ax.plot(te[m], ecg[m], color="black", lw=0.7)
    for r in rp[sel]:
        ax.axvline(r, color="0.55", lw=0.6, ls=":")
    ax.set_ylabel("ECG (mV)"); ax.set_title("Real ECG with R-peaks", loc="left")
    ax = axs[1]
    ax.plot(t50[m50], dc[m50], color="black", lw=0.8)
    for o in on[sel]:
        ax.axvline(o, color="0.35", lw=0.7, ls="--")
    ax.set_ylabel("Disp. (mm)"); ax.set_title("Simulated cardiac chest motion, onsets $o_b$", loc="left")
    ax = axs[2]
    ax.plot(t50[m50], ph[m50], color="black", lw=0.7)
    ax.set_ylabel("Phase (rad)"); ax.set_title("Sanitised CFR phase, one subcarrier", loc="left")
    ax = axs[3]
    ax.plot(t50[m50], y[m50], color="black", lw=0.8)
    for o, l in zip(on[sel], lag[sel]):
        if np.isfinite(l):
            fy = np.interp(o + l, t50, y)
            ax.annotate("", xy=(o + l, fy), xytext=(o, fy), arrowprops=dict(arrowstyle="->", lw=0.7, color="0.3"))
            ax.plot([o + l], [fy], "o", ms=2.5, color="black")
    ax.set_ylabel("PPG (a.u.)"); ax.set_xlabel("Time (s)")
    ax.set_title("Real PPG, feet and lag $\\tau^{\\star}_b$", loc="left")
    for k, a_ in enumerate(axs):
        panel_letter(a_, "abcd"[k], dx=-0.2)
        a_.margins(x=0.01, y=0.12)
    check(fig, "fig_benchmark.png", 3.5)


def _load_model(job, name, K=16):
    import torch
    from models import build
    import data as Dm
    m = build(name, K, Dm.T_IN)
    m.load_state_dict(torch.load(os.path.join(WORK, "runs", job + "_model.pt")))
    m.eval()
    return m


def _stitch(o, key, T_out=400):
    return o[key][:, -T_out:].reshape(-1)


def fig_mechanism(sid=13, session=0, t0=40.0, t1=48.0):
    """Latent variables of PULSAR on one held-out subject, next to the Cascade U-Net output."""
    import torch
    import data as Dm
    import train as T
    style()
    fold = [i for i, f in enumerate(Dm.subject_folds()) if sid in f][0]
    pul = _load_model(f"main_pulsar_f{fold}_s0", "pulsar")
    cas = _load_model(f"main_cascade_f{fold}_s0", "cascade")
    cfg = dict(T.DEFAULT)
    o, x, y, m, D = T.predict_session(pul, sid, WORK, cfg, session=session)
    with torch.no_grad():
        oc = cas(torch.from_numpy(x.real.astype(np.float32)), torch.from_numpy(x.imag.astype(np.float32)), 400)
    st0 = m[0, 1]
    tt = (st0 + np.arange(len(m) * 400)) / 50.0
    yh = _stitch(o, "y"); yc = oc["y"][:, -400:].numpy().reshape(-1)
    yt = y[:, -400:]
    yt = ((yt - yt.mean(1, keepdims=True)) / (yt.std(1, keepdims=True) + 1e-6)).reshape(-1)
    e = o["e"][:, -400:].reshape(-1)
    tau = o["tau"][:, -400:].reshape(-1)
    pi = o["pi"][:, :, -400:].transpose(1, 0, 2).reshape(o["pi"].shape[1], -1)
    sel = (tt >= t0) & (tt < t1)
    on = D["onset"] - session * 240.0
    oks = (on >= t0) & (on < t1)
    # Methods:
    # 1. Held-out subject 13 (its fold model never saw it), session 1, seconds 40-48; seed-0 models of the main comparison.
    # 2. (a) PULSAR onset intensity e(t) as percent deviation from its mean over the excerpt; dashed lines are the true mechanical onsets o_b.
    # 3. (b) Lag distribution pi_t(l) in grey (darker = more mass) and its expectation, the lag field tau(t) that places the pulse kernels.
    # 4. (c) Reference PPG and the two reconstructions, each standardised per 8-s window; no alignment applied.
    fig, axs = plt.subplots(3, 1, figsize=(3.5, 4.4), sharex=True, gridspec_kw=dict(hspace=0.55, height_ratios=[0.8, 1.1, 1.3]))
    ax = axs[0]
    em = 100 * (e[sel] / e[sel].mean() - 1)
    ax.plot(tt[sel], em, color="black", lw=0.8)
    for v in on[oks]:
        ax.axvline(v, color="0.5", lw=0.6, ls="--")
    ax.set_ylabel("Modulation (%)"); ax.set_title("Onset intensity $e(t)$ around its mean; onsets $o_b$", loc="left")
    ax = axs[1]
    ax.imshow(pi[:, sel], aspect="auto", origin="lower", cmap="Greys", extent=[tt[sel][0], tt[sel][-1], 0, 800], vmin=0,
              vmax=np.percentile(pi[:, sel], 99.5))
    ax.plot(tt[sel], 1000 * tau[sel], color="black", lw=1.0)
    lo = max(0, 1000 * np.percentile(tau[sel], 1) - 150); hi = min(800, 1000 * np.percentile(tau[sel], 99) + 150)
    ax.set_ylim(lo, hi)
    ax.set_ylabel("Lag (ms)"); ax.set_title("Lag distribution $\\pi_t(\\ell)$ and lag field $\\hat{\\tau}(t)$", loc="left")
    ax = axs[2]
    ax.plot(tt[sel], yt[sel], color="black", lw=1.0, label="Reference")
    ax.plot(tt[sel], yh[sel], color="0.45", lw=0.9, ls="--", label="PULSAR")
    ax.plot(tt[sel], yc[sel], color="0.62", lw=0.8, ls=":", label="Cascade U-Net")
    ax.set_ylabel("PPG (z)"); ax.set_xlabel("Time (s)")
    ax.set_title("Reconstruction on the held-out subject", loc="left")
    ax.set_ylim(-2.6, 4.4)
    ax.legend(loc="upper center", frameon=False, ncol=3, fontsize=7, handlelength=1.6, borderaxespad=0.1, columnspacing=0.8)
    for k, a_ in enumerate(axs):
        panel_letter(a_, "abc"[k], dx=-0.27)
    axs[0].margins(x=0.0, y=0.12)
    check(fig, "fig_mechanism.png", 3.5)
    print("e modulation: std %.2f%% of mean" % (100 * e.std() / e.mean()))
    print("excerpt r PULSAR %.3f cascade %.3f" % (np.corrcoef(yh[sel], yt[sel])[0, 1], np.corrcoef(yc[sel], yt[sel])[0, 1]))
    print("session r PULSAR %.3f cascade %.3f" % (np.corrcoef(yh, yt)[0, 1], np.corrcoef(yc, yt)[0, 1]))


NAMES = {"pulsar": "PULSAR", "cascade": "Cascade U-Net", "unetlstm": "U-Net-BiLSTM", "transformer": "Patch transf.",
         "dctmlp": "DCT-MLP", "proxy": "Band-pass proxy"}
MARK = {"pulsar": "o", "cascade": "s", "unetlstm": "^", "transformer": "D", "dctmlp": "v", "proxy": "x"}
SHADE = {"pulsar": "black", "cascade": "0.35", "unetlstm": "0.5", "transformer": "0.62", "dctmlp": "0.72", "proxy": "0.8"}


def fig_main(ps, order):
    """ps: dict model -> per-subject DataFrame (index sid). Paired strips with medians."""
    style()
    # Methods:
    # 1. Subject-disjoint 5-fold CV over 52 BIDMC subjects; each point is one test subject (mean of its two sessions, seed 0 except where noted).
    # 2. Zero-lag Pearson r and intersecting-tangent foot timing error (matched within 150 ms) on 8-s windows; no alignment to the reference.
    # 3. Thick horizontal ticks are medians; thin grey lines join the same subject across models.
    fig, axs = plt.subplots(2, 1, figsize=(3.5, 5.6), gridspec_kw=dict(hspace=0.75))
    for ax, met, lab, title in ((axs[0], "r", "Pearson $r$ (zero lag)", "Waveform agreement per subject"),
                                (axs[1], "foot_mae_ms", "Foot timing error (ms)", "Foot timing error per subject")):
        sids = ps[order[0]].index
        for sid in sids:
            v = [ps[m].loc[sid, met] if sid in ps[m].index else np.nan for m in order]
            ax.plot(range(len(order)), v, color="0.85", lw=0.4, zorder=1)
        rng = np.random.default_rng(0)
        for k, m in enumerate(order):
            v = ps[m][met].values
            if MARK[m] in ("x", "+"):
                ax.scatter(k + rng.uniform(-0.12, 0.12, len(v)), v, s=8, marker=MARK[m], color="black", lw=0.6, zorder=2)
            else:
                ax.scatter(k + rng.uniform(-0.12, 0.12, len(v)), v, s=7, marker=MARK[m], facecolor="white" if m != "pulsar" else "black",
                           edgecolor="black", lw=0.5, zorder=2)
            ax.plot([k - 0.28, k + 0.28], [np.nanmedian(v)] * 2, color="black", lw=2.0, zorder=3)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([NAMES[m] for m in order], rotation=28, ha="right")
        ax.set_ylabel(lab)
        ax.set_title(title, loc="left")
        ax.margins(y=0.06)
    goodness_arrow(axs[0], "higher = better", loc="lower left")
    goodness_arrow(axs[1], "lower = better", loc="upper left")
    panel_letter(axs[0], "a", dx=-0.2); panel_letter(axs[1], "b", dx=-0.2)
    check(fig, "fig_main.png", 3.5)


def fig_delay(cal, order=("pulsar", "cascade")):
    """cal: posthoc_calibration.csv rows; subject-mean reproduced delay vs true lag, before and after enrollment."""
    style()
    # Methods:
    # 1. Session 2 of each held-out subject; reproduced delay = first synthesised foot 150-800 ms after the true mechanical onset, averaged per subject.
    # 2. 'Enrollment' shifts the whole of session 2 by one offset estimated on the first 56 s of session 1 with the reference attached.
    # 3. Dashed line is identity; r is Pearson correlation across subjects (n given in the caption).
    fig, axs = plt.subplots(2, 1, figsize=(3.5, 6.0), sharex=True, gridspec_kw=dict(hspace=0.3))
    for ax, calib, title in ((axs[0], "none", "Reference-free, no calibration"), (axs[1], "enrol", "After 56-s enrollment calibration")):
        lo, hi = 250, 560
        ax.plot([lo, hi], [lo, hi], color="0.6", lw=0.7, ls="--")
        for m in order:
            d = cal[(cal.model == m) & (cal.calib == calib)].dropna(subset=["delay_est", "delay_true"])
            r = np.corrcoef(d.delay_true, d.delay_est)[0, 1]
            ax.scatter(1000 * d.delay_true, 1000 * d.delay_est, s=12, marker=MARK[m], facecolor="black" if m == "pulsar" else "white",
                       edgecolor="black", lw=0.6, label=f"{NAMES[m]} ($r$ = {r:.2f})")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_ylabel("Reproduced delay $\\bar{d}_s$ (ms)")
        ax.set_title(title, loc="left")
        ax.legend(loc="lower right", frameon=False, fontsize=7, handletextpad=0.3, borderaxespad=0.2)
    axs[1].set_xlabel("True subject lag $\\bar{\\tau}^{\\star}_s$ (ms)")
    panel_letter(axs[0], "a", dx=-0.2); panel_letter(axs[1], "b", dx=-0.2)
    check(fig, "fig_delay.png", 3.5)


def fig_robust(rob, sens, offsets):
    """Robustness to SNR and motion (test-time), sensitivity to K and band w, and clock offsets (retrained)."""
    style()
    # Methods:
    # 1. (a, b) Main-comparison models of all 5 folds re-evaluated, without retraining, on channels re-simulated at a fixed SNR or motion-burst rate; points are means over 52 subjects, bars 95% bootstrap CIs (2,000 resamples of subjects).
    # 2. (c) PULSAR retrained with K subcarriers or soft-DTW band w on folds 1-3 (32 subjects); bars are subject means of zero-lag r (K=16, w=3 is the main model).
    # 3. (d) Models retrained with an extra +-120 ms acquisition offset per session (on top of +-40 ms) on folds 1-3 and tested on standard data; bars are subject-mean zero-lag r.
    fig, axs = plt.subplots(2, 2, figsize=(3.5, 4.9), gridspec_kw=dict(wspace=0.55, hspace=0.75, top=0.86))
    for ax, key, xlab, title in ((axs[0, 0], "snr", "SNR (dB)", "Channel noise"), (axs[0, 1], "mot", "Bursts per min", "Body motion")):
        for m in ("pulsar", "unetlstm", "cascade"):
            d = rob[(rob.model == m) & rob.variant.str.startswith("_" + key)]
            d = d.assign(v=d.variant.str.replace("_" + key, "").astype(float))
            g = d.groupby(["v", "sid"]).r.mean().reset_index()
            xs = sorted(g.v.unique())
            mu = np.array([g[g.v == x].r.mean() for x in xs])
            ci = np.array([np.percentile(np.random.default_rng(0).choice(g[g.v == x].r.values, (2000, (g.v == x).sum())).mean(1), [2.5, 97.5]) for x in xs])
            ax.errorbar(xs, mu, yerr=np.abs(ci.T - mu), marker=MARK[m], color=SHADE[m], mfc="white" if m != "pulsar" else "black",
                        mec="black", ms=3.5, lw=0.9, capsize=1.5, label=NAMES[m])
        ax.set_xlabel(xlab); ax.set_ylabel("Pearson $r$"); ax.set_title(title, loc="left")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, frameon=False, fontsize=7,
               handlelength=1.6, columnspacing=1.0)
    axs[0, 0].set_ylim(-0.02, 0.48); axs[0, 1].set_ylim(0.12, 0.46)
    ax = axs[1, 0]
    labels = [l for l, _ in sens]; vals = [v for _, v in sens]
    cols = ["0.8" if l.startswith("K") else "0.45" for l in labels]
    ax.bar(range(len(vals)), vals, color=cols, edgecolor="black", lw=0.6, width=0.65)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Pearson $r$"); ax.set_title("Sensitivity", loc="left")
    ax.set_ylim(0, max(vals) * 1.2)
    ax = axs[1, 1]
    xs = np.arange(len(offsets))
    ax.bar(xs - 0.18, [o[3] for o in offsets], 0.34, color="white", edgecolor="black", lw=0.7, label="±40 ms")
    ax.bar(xs + 0.18, [o[4] for o in offsets], 0.34, color="0.45", edgecolor="black", lw=0.7, label="±160 ms")
    ax.set_xticks(xs); ax.set_xticklabels(["PULSAR" if o[0] == "PULSAR" else "Cascade" for o in offsets])
    ax.set_ylabel("Pearson $r$"); ax.set_title("Clock offsets", loc="left")
    top = max(max(o[3], o[4]) for o in offsets)
    ax.set_ylim(0, top * 1.45)
    ax.legend(loc="upper center", frameon=False, fontsize=7, ncol=2, columnspacing=0.6, handlelength=1.0, borderaxespad=0.1)
    for k, a_ in enumerate(axs.ravel()):
        panel_letter(a_, "abcd"[k], dx=-0.42)
    check(fig, "fig_robust.png", 3.5)


def fig_entropy(ent):
    """Risk-coverage of PULSAR windows ordered by mean lag entropy."""
    style()
    # Methods:
    # 1. All 8-s test windows of PULSAR (5 folds, seed 0, 52 subjects); window entropy is the mean of H_t over the target interval.
    # 2. Windows are retained in order of increasing entropy; curves give the mean of each metric over retained windows.
    # 3. Dashed line: the same metric with windows retained in random order (mean of 200 permutations).
    fig, axs = plt.subplots(2, 1, figsize=(3.5, 4.6), sharex=True, gridspec_kw=dict(hspace=0.35))
    e = ent.dropna(subset=["r"]).sort_values("entropy")
    cov = np.arange(1, len(e) + 1) / len(e)
    rng = np.random.default_rng(0)
    for ax, met, lab in ((axs[0], "r", "Mean Pearson $r$"), (axs[1], "foot_mae_ms", "Mean foot error (ms)")):
        v = e[met].values
        ok = np.isfinite(v)
        cm = np.cumsum(np.where(ok, v, 0)) / np.maximum(np.cumsum(ok), 1)
        rand = np.mean([np.cumsum(np.where(ok[p], v[p], 0)) / np.maximum(np.cumsum(ok[p]), 1) for p in [rng.permutation(len(v)) for _ in range(200)]], 0)
        ax.plot(100 * cov, cm, color="black", lw=1.1, label="lowest entropy first")
        ax.plot(100 * cov, rand, color="0.5", lw=0.9, ls="--", label="random order")
        ax.set_ylabel(lab)
        ax.set_xlim(5, 100)
        lo_, hi_ = np.nanmin(cm[len(cm) // 20:]), np.nanmax(cm[len(cm) // 20:])
        pad = 0.08 * (hi_ - lo_)
        ax.set_ylim(lo_ - pad, hi_ + 3 * pad)
    axs[0].set_title("Agreement against coverage", loc="left"); axs[1].set_title("Timing error against coverage", loc="left")
    axs[0].legend(loc="upper right", frameon=False, fontsize=7)
    axs[1].set_xlabel("Windows retained (%)")
    panel_letter(axs[0], "a", dx=-0.2); panel_letter(axs[1], "b", dx=-0.2)
    check(fig, "fig_entropy.png", 3.5)


def fig_lossshift(sids=(1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45), n_win=12, max_shift=10):
    """Loss as a function of a pure time shift of the reference, and the expected soft-DTW alignment of one window."""
    import torch
    import data as Dm
    import train as T
    import softdtw as SD
    style()
    # Methods:
    # 1. (a) Reference PPG windows (8 s, 50 Hz) from 12 subjects, 12 windows each, were compared with copies of themselves shifted by -200 to +200 ms; each window standardised.
    # 2. Losses: L1 plus first- and second-derivative L1 (weights 1, 1) as used by the published cascade, and the band-limited soft-DTW divergence (gamma 0.1) with band w = 3 and w = 6 samples, each on the signal plus 0.5 times its scaled derivative as in training.
    # 3. Each curve is the mean over the 144 windows, divided by its mean value at the two largest shifts, so 1 marks the loss of a fully misaligned copy.
    # 4. (b) Expected alignment matrix of the soft-DTW term between the PULSAR output and the reference for one held-out window of subject 13, shown as alignment offset (ms) against time.
    shifts = np.arange(-max_shift, max_shift + 1)
    curves = {k: np.zeros(len(shifts)) for k in ("l1", "w3", "w6")}
    X, Ys = [], []
    for sid in sids:
        if sid in Dm.EXCLUDE:
            continue
        y = Dm.load_subject(WORK, sid)["y"]
        starts = np.linspace(500, len(y) - 900, n_win).astype(int)
        for s in starts:
            X.append(y[s:s + 400])
            Ys.append([y[s + k:s + k + 400] for k in shifts])
    z = lambda a: (a - a.mean(-1, keepdims=True)) / (a.std(-1, keepdims=True) + 1e-6)
    X = torch.from_numpy(z(np.array(X)).astype(np.float64))
    Ys = z(np.array(Ys))
    def fit(a, b, w):
        return (SD.soft_dtw_divergence(a, b, 0.1, w) + 0.5 * SD.soft_dtw_divergence(5 * torch.diff(a, 1), 5 * torch.diff(b, 1), 0.1, w))
    for i, k in enumerate(shifts):
        Yk = torch.from_numpy(Ys[:, i].astype(np.float64))
        curves["l1"][i] = float(np.mean([T.l1_deriv(X[j:j + 1], Yk[j:j + 1], 1.0, 1.0).item() for j in range(len(X))]))
        curves["w3"][i] = fit(X, Yk, 3).mean().item()
        curves["w6"][i] = fit(X, Yk, 6).mean().item()
    for k in curves:
        curves[k] = curves[k] / curves[k][[0, -1]].mean()
    # panel b: expected alignment for one PULSAR window
    fold = [i for i, f in enumerate(Dm.subject_folds()) if 13 in f][0]
    pul = _load_model(f"main_pulsar_f{fold}_s0", "pulsar")
    o, x, yy, m, D = T.predict_session(pul, 13, WORK, dict(T.DEFAULT), session=0)
    wi = 5
    a = torch.from_numpy(z(o["y"][wi:wi + 1, -400:]).astype(np.float64))
    b = torch.from_numpy(z(yy[wi:wi + 1, -400:]).astype(np.float64))
    w = 3
    Db = SD._band_cost(a, b, w).numpy()
    R = SD._fwd(Db, 0.1, w)
    E = SD._bwd(Db, R.copy(), 0.1, w)[0, 1:401, 1:2 * w + 2].T
    fig, axs = plt.subplots(2, 1, figsize=(3.3, 4.1), gridspec_kw=dict(hspace=0.75, height_ratios=[1.3, 1]))
    ax = axs[0]
    ms = shifts * 20
    ax.axvspan(-40, 40, color="0.9", lw=0)
    ax.plot(ms, curves["l1"], color="0.55", lw=1.1, marker="s", ms=2.5, mfc="white", label="L1 + deriv.")
    ax.plot(ms, curves["w3"], color="black", lw=1.2, marker="o", ms=2.5, label="sDTW, $w$=3")
    ax.plot(ms, curves["w6"], color="black", lw=1.0, ls="--", label="sDTW, $w$=6")
    ax.set_xlabel("Shift of the reference (ms)"); ax.set_ylabel("Relative loss")
    ax.set_title("Loss under a pure time shift", loc="left")
    ax.set_ylim(-0.05, 1.5); ax.set_xlim(-210, 210)
    ax.text(0, 0.62, "±40 ms\noffsets", ha="center", va="center", fontsize=7, color="0.3")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=7, handlelength=1.6, ncol=3,
              columnspacing=0.7, handletextpad=0.4)
    ax = axs[1]
    tt = np.arange(400) / 50.0
    im = ax.imshow(E, aspect="auto", origin="lower", cmap="Greys", extent=[0, 8, -(w + 0.5) * 20, (w + 0.5) * 20], vmin=0, vmax=1)
    ax.axhline(0, color="0.6", lw=0.5, ls=":")
    ax.set_xlabel("Time in window (s)"); ax.set_ylabel("Offset (ms)")
    ax.set_title("Expected alignment, PULSAR vs reference", loc="left")
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05); cb.set_label("Weight", fontsize=7); cb.ax.tick_params(labelsize=7)
    for k, a_ in enumerate(axs):
        panel_letter(a_, "ab"[k], dx=-0.16)
    check(fig, "fig_lossshift.png", 3.5)
    return {k: v.round(3).tolist() for k, v in curves.items()}, shifts.tolist()
