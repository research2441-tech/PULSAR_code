"""
export_stats.py
Computes every number quoted in the manuscript and writes stats.json (scalars) and tables.json
(table rows) to the folder given as the first argument.
"""
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.stats as st
import torch

import analyze as A
import data as Dm
from models import build

O = A.OUT
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else "."
S, TB = {}, {}


def f2(x, d=2):
    return float(np.round(x, d))


def pfmt(p):
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        return f"{p / 10 ** e:.1f}e{e}"
    return f"{p:.3f}"


def pstr(p):
    """p-value as LaTeX-free text for tables."""
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        return f"{p / 10 ** e:.1f}×10^{e}"
    return f"{p:.3f}"


def pmath(p):
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        return f"${p / 10 ** e:.1f}\\times10^{{{e}}}$"
    return f"{p:.3f}"


# ------------------------------------------------------------------ main comparison
res, stats, ps = A.main_tables()
names = ["PULSAR", "U-Net-BiLSTM", "Cascade U-Net", "DCT-MLP", "Patch transformer", "Band-pass proxy"]
rows = []
for n in names:
    r = res[n]
    def cell(k, scale=1.0, d=2):
        m, sd, lo, hi = r[k]
        return f"{m * scale:.{d}f} ± {sd * scale:.{d}f} [{lo * scale:.{d}f}, {hi * scale:.{d}f}]"
    rows.append([n, cell("r"), cell("mae"), cell("foot_mae_ms", d=1), cell("foot_rate", 100, 1), cell("peak_mae_ms", d=1), cell("hr_mae", d=1)])
TB["main_rows"] = rows
P, C, L = res["PULSAR"], res["Cascade U-Net"], res["U-Net-BiLSTM"]
S.update(r_pul=f2(P["r"][0]), r_pul_lo=f2(P["r"][2]), r_pul_hi=f2(P["r"][3]), r_cas=f2(C["r"][0]), r_lstm=f2(L["r"][0]),
         foot_pul=f2(P["foot_mae_ms"][0], 1), foot_cas=f2(C["foot_mae_ms"][0], 1), foot_lstm=f2(L["foot_mae_ms"][0], 1),
         rate_pul=f2(100 * P["foot_rate"][0], 1), rate_cas=f2(100 * C["foot_rate"][0], 1), rate_lstm=f2(100 * L["foot_rate"][0], 1),
         mae_pul=f2(P["mae"][0]), mae_lstm=f2(L["mae"][0]), hr_pul=f2(P["hr_mae"][0], 1), hr_cas=f2(C["hr_mae"][0], 1), hr_lstm=f2(L["hr_mae"][0], 1),
         dfoot_lstm=f2(L["foot_mae_ms"][0] - P["foot_mae_ms"][0], 1), dr_cas=f2(P["r"][0] - C["r"][0]),
         drate_cas=f2(100 * (P["foot_rate"][0] - C["foot_rate"][0]), 1), rate_tr=f2(100 * res["Patch transformer"]["foot_rate"][0], 1))
sc, sl = stats["Cascade U-Net"], stats["U-Net-BiLSTM"]
S.update(p_r_cas=pmath(sc["r"]["p_holm"]), rrb_r_cas=f2(sc["r"]["rrb"]), p_rmse_cas=pmath(sc["rmse"]["p_holm"]),
         p_foot_cas=pmath(sc["foot_mae_ms"]["p_holm"]), rrb_foot_cas=f2(sc["foot_mae_ms"]["rrb"]), p_rate_cas=pmath(sc["foot_rate"]["p_holm"]),
         p_peak_cas=pmath(sc["peak_mae_ms"]["p_holm"]), p_r_lstm=pmath(sl["r"]["p_holm"]), p_rate_lstm=pmath(sl["foot_rate"]["p_holm"]),
         p_mae_lstm=pmath(sl["mae"]["p_holm"]), p_foot_lstm=pmath(sl["foot_mae_ms"]["p_holm"]), rrb_foot_lstm=f2(sl["foot_mae_ms"]["rrb"]),
         p_max_cas=pfmt(max(sc[k]["p_holm"] for k in ("r", "foot_mae_ms", "foot_rate"))))
j = ps["PULSAR"].index.intersection(ps["Cascade U-Net"].index)
S["win_r_cas"] = int((ps["PULSAR"].loc[j, "r"] > ps["Cascade U-Net"].loc[j, "r"]).sum())
S["win_foot_cas"] = int((ps["PULSAR"].loc[j, "foot_mae_ms"] < ps["Cascade U-Net"].loc[j, "foot_mae_ms"]).sum())
S["n_tr_feet"] = int(ps["Patch transformer"]["foot_mae_ms"].notna().sum())
srows = []
for n in ["U-Net-BiLSTM", "Cascade U-Net", "DCT-MLP", "Patch transformer", "Band-pass proxy"]:
    s = stats[n]
    srows.append([n] + [f"{pmath(s[k]['p_holm'])} ({s[k]['rrb']:+.2f})" for k in ("r", "foot_mae_ms", "foot_rate", "hr_mae")])
TB["stat_rows"] = srows
tv = []
for pat in ("main_transformer_f*_s0_info.json", "tune_transformer_lr3e-4_f*_s0_info.json"):
    tv.append(np.mean([min(h[2] for h in json.load(open(f))["hist"]) for f in glob.glob(os.path.join(O, pat))]))
S["tr_val_a"], S["tr_val_b"] = f2(tv[0], 3), f2(tv[1], 3)

# ------------------------------------------------------------------ latent behaviour (entropy, lag field, e modulation)
ent = pd.read_csv(os.path.join(O, "posthoc_entropy.csv"))
e = ent.dropna(subset=["r"])
S["n_win"] = len(e)
S["ent_med"] = f2(e.entropy.median())
rr = st.spearmanr(e.entropy, e.r); ef = e.dropna(subset=["foot_mae_ms"]); rf = st.spearmanr(ef.entropy, ef.foot_mae_ms)
S.update(ent_rho_r=f2(rr.statistic), ent_p_r=pmath(rr.pvalue), ent_rho_foot=f2(rf.statistic), ent_p_foot=pmath(rf.pvalue))
k50 = e.sort_values("entropy").iloc[: len(e) // 2]
S.update(ent_r_100=f2(e.r.mean()), ent_r_50=f2(k50.r.mean()), ent_foot_100=f2(e.foot_mae_ms.mean(), 1), ent_foot_50=f2(k50.foot_mae_ms.mean(), 1))
se = e.groupby("sid")[["entropy", "r"]].mean(); rs_ = st.spearmanr(se.entropy, se.r)
S.update(ent_rho_sub=f2(rs_.statistic), ent_p_sub=pmath(rs_.pvalue))
lf = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(O, "main_pulsar_f*_s0_lags.csv"))]) if glob.glob(os.path.join(O, "main_pulsar_f*_s0_lags.csv")) else None

# ------------------------------------------------------------------ delay fidelity and calibration
cal = pd.read_csv(os.path.join(O, "posthoc_calibration.csv"))
drows = []
dname = {"pulsar": "PULSAR", "unetlstm": "U-Net-BiLSTM", "cascade": "Cascade U-Net"}
for m in ("pulsar", "unetlstm", "cascade"):
    for c, cn in (("none", "none"), ("enrol", "56-s enrollment")):
        g = cal[(cal.model == m) & (cal.calib == c)].dropna(subset=["delay_est"])
        r = st.pearsonr(g.delay_est, g.delay_true)
        mae = 1000 * (g.delay_est - g.delay_true).abs().mean(); bias = 1000 * (g.delay_est - g.delay_true).mean()
        drows.append([dname[m], cn, f"{r.statistic:.2f}", f"{mae:.1f}", f"{bias:+.1f}", f"{g.foot_mae_ms.mean():.1f}"])
        tag = {"pulsar": "pul", "unetlstm": "lstm", "cascade": "cas"}[m]
        S[f"delay_r_{tag}_{c}"] = f2(r.statistic)
        S[f"delay_p_{tag}_{c}"] = pmath(r.pvalue)
        S[f"delay_mae_{tag}_{c}"] = f2(mae, 1)
        S[f"r_{tag}_s2_{c}"] = f2(g.r.mean())
TB["delay_rows"] = drows
S["delay_r_max_none"] = f2(max(S[f"delay_r_{t}_none"] for t in ("pul", "lstm", "cas")))
S["off_pul"] = int(round(cal[(cal.model == "pulsar") & (cal.calib == "enrol")].offset_ms.abs().median()))
pe = cal[cal.calib == "enrol"].pivot(index="sid", columns="model", values="foot_mae_ms")
pr = cal[cal.calib == "enrol"].pivot(index="sid", columns="model", values="r")
S["p_cal_r_lstm"] = pmath(st.wilcoxon(pr.pulsar, pr.unetlstm).pvalue)
S["p_cal_foot_lstm"] = pmath(st.wilcoxon(pe.pulsar, pe.unetlstm).pvalue)
beats = pd.read_csv(os.path.join(O, "posthoc_delays.csv"))
g = beats[beats.model == "pulsar"]
sub = g.groupby("sid")[["delay_est", "lag_true"]].mean()
S["delay_bias_pul"] = f2(1000 * (sub.delay_est - sub.lag_true).mean(), 1)
ses = g.groupby(["sid", "session"])[["delay_est", "lag_true"]].mean()
a = ses.delay_est.unstack(); t = ses.lag_true.unstack()
S["icc_pul"] = f2(A.icc31(a[0].values, a[1].values)); S["icc_true"] = f2(A.icc31(t[0].values, t[1].values))

# ------------------------------------------------------------------ efficiency
eff = []
torch.set_num_threads(1)
for m, n in (("pulsar", "PULSAR"), ("unetlstm", "U-Net-BiLSTM"), ("cascade", "Cascade U-Net"), ("transformer", "Patch transformer"), ("dctmlp", "DCT-MLP")):
    net = build(m, 16, Dm.T_IN).eval()
    xr = torch.randn(64, 16, Dm.T_IN); xi = torch.randn(64, 16, Dm.T_IN)
    with torch.no_grad():
        net(xr, xi, Dm.T_OUT)
        t0 = time.time()
        for _ in range(3):
            net(xr, xi, Dm.T_OUT)
        lat = (time.time() - t0) / 3 / 64 * 1000
    infos = [json.load(open(f)) for f in glob.glob(os.path.join(O, f"main_{m}_f*_s0_info.json"))]
    tr = np.mean([i["train_time"] for i in infos]) / 60
    par = sum(p.numel() for p in net.parameters())
    eff.append([n, f"{par / 1e3:.1f}k" if par < 1e6 else f"{par / 1e6:.2f}M", f"{lat:.2f}", f"{tr:.1f}"])
    tag = {"pulsar": "pul", "cascade": "cas", "unetlstm": "lstm"}.get(m)
    if tag:
        S[f"par_{tag}"] = f"{par:,}"; S[f"lat_{tag}"] = f2(lat, 2); S[f"train_{tag}"] = f2(tr, 1)
TB["eff_rows"] = eff

# ------------------------------------------------------------------ dataset and implementation tables
coh = json.load(open(os.path.join(OUTDIR, "stats_cohort.json")))
TB["data_rows"] = [
    ["Source", "BIDMC PPG and Respiration (PhysioNet), ICU"],
    ["Subjects", f"{coh['n_subj']} of 53 ({coh['n_female']} F, {coh['n_male']} M, 1 n/r)"],
    ["Real signals", "PPG, ECG II, impedance respiration, 125 Hz"],
    ["Duration", "8 min per subject = 2 sessions of 4 min"],
    ["Heart rate", f"median {coh['hr_med']} bpm (range {coh['hr_min']} to {coh['hr_max']})"],
    ["True lag $\\tau_b^{\\star}$", f"median {coh['lag_med']:.0f} ms; within-subject SD {coh['lag_sd_med']} ms"],
    ["Simulated radio", "OFDM, 5.23 GHz, 52 active subcarriers, 100 Hz"],
    ["Channel SNR", f"{coh['snr_min']} to {coh['snr_max']} dB (per subject)"],
    ["Impairments", "AGC drift, CFO and phase noise, timing jitter, motion bursts"],
    ["Acquisition offset", "constant per session, uniform in ±40 ms"],
    ["Windows", "8-s target + 1.92-s context; 29 test windows per session"],
    ["Split", "5-fold, subject-disjoint (11, 11, 10, 10, 10)"],
]
TB["impl_rows"] = [
    ["Framework / hardware", f"PyTorch {coh['torch_ver']}, CPU, 2 cores"],
    ["Optimiser", "AdamW, lr $10^{-3}$, weight decay $10^{-4}$, cosine"],
    ["Batch / epochs", "32 / at most 25, early stopping (patience 5)"],
    ["Training windows", "stride 6 s, augmentation after the split"],
    ["PULSAR encoder", "2 complex conv layers, $C=24$, kernel 5"],
    ["Context network", "4 residual TCN blocks, 64 channels, dilations 1 to 8"],
    ["Lag grid", "$L+1=41$ values, 0 to 800 ms, $\\Delta_\\tau=20$ ms"],
    ["Synthesis", "$J=96$ (1.92 s), two gamma waves"],
    ["Loss weights", "$\\lambda_d=0.5$, $\\lambda_0=0.5$, $\\lambda_{\\mathrm{tv}}=1$, $\\lambda_{\\mathrm{m}}=1$, $\\lambda_{\\mathrm{sp}}=0.05$"],
    ["Soft-DTW", "$\\gamma=0.1$, band $w=3$ (60 ms)"],
    ["Baseline losses", "L1 + first- and second-derivative L1"],
    ["Statistics", "Wilcoxon, Holm, rank-biserial, 10,000 bootstrap draws"],
]

# ------------------------------------------------------------------ mechanism statistics (cohort)
from models import PULSAR  # noqa: E402
lagf, emod = [], []
with torch.no_grad():
    for f, test in enumerate(Dm.subject_folds()):
        net = build("pulsar", 16, Dm.T_IN)
        net.load_state_dict(torch.load(os.path.join(O, f"main_pulsar_f{f}_s0_model.pt")))
        net.eval()
        for sid in test:
            D = Dm.load_subject(A.WORK, sid, 16)
            x, y, m = Dm.make_windows(D, Dm.T_OUT, sessions=(0,))
            o = net(torch.from_numpy(x.real.astype(np.float32)), torch.from_numpy(x.imag.astype(np.float32)), Dm.T_OUT)
            tau = o["tau"][:, -Dm.T_OUT:].numpy(); e_ = o["e"][:, -Dm.T_OUT:].numpy()
            lagf.append((sid, 1000 * tau.mean(), 1000 * tau.std(axis=1).mean()))
            emod.append(100 * (e_.std(axis=1) / e_.mean(axis=1)).mean())
lagf = np.array(lagf)
S["lag_field_ms"] = int(round(np.median(lagf[:, 1])))
S["lag_field_iqr"] = f"{np.percentile(lagf[:, 1], 25):.0f} to {np.percentile(lagf[:, 1], 75):.0f}"
S["lag_field_within_sd"] = f2(np.median(lagf[:, 2]), 1)
S["e_mod"] = f"{np.median(emod):.2f}"
S["delay_r_min_none"] = f2(min(S[f"delay_r_{t}_none"] for t in ("pul", "lstm", "cas")))

# ------------------------------------------------------------------ ablation (folds 0-2)
abl_names = [("main_pulsar", "Full PULSAR"), ("abl_nocx", "Real-valued encoder"), ("abl_nolag", "Constant lag (no lag head)"),
             ("abl_nosync", "Free decoder (no kernels)"), ("abl_l1loss", "L1 + derivative loss"), ("abl_nopriors", "No lag priors")]
full = A.per_subject(A.load("main_pulsar_f[012]_s0_metrics.csv"))
S["n_abl"] = len(full)
arows, abl_vals = [], {}
for key, nm in abl_names:
    df = A.load(f"{key}_f[012]_s0_metrics.csv")
    if not len(df):
        continue
    ps_ = A.per_subject(df)
    abl_vals[key] = ps_
    if key == "main_pulsar":
        arows.append([nm, f"{ps_.r.mean():.3f}", f"{ps_.foot_mae_ms.mean():.1f}", f"{100 * ps_.foot_rate.mean():.1f}", "-", "-"])
    else:
        c = A.compare(full, ps_, ["r", "foot_mae_ms"])
        arows.append([nm, f"{ps_.r.mean():.3f}", f"{ps_.foot_mae_ms.mean():.1f}", f"{100 * ps_.foot_rate.mean():.1f}", c["r"]["p"], c["foot_mae_ms"]["p"]])
pr_ = [r[4] for r in arows if r[4] != "-"]; pf_ = [r[5] for r in arows if r[5] != "-"]
hr_, hf_ = A.holm(pr_), A.holm(pf_)
k = 0
for r in arows:
    if r[4] != "-":
        r[4], r[5] = pmath(hr_[k]), pmath(hf_[k]); k += 1
TB["abl_rows"] = arows
if abl_vals:
    def mv(key, col, sc=1.0):
        return f2(abl_vals[key][col].mean() * sc, 3 if col == "r" else 1) if key in abl_vals else float("nan")
    S.update(abl_r_full=mv("main_pulsar", "r"), abl_r_nocx=mv("abl_nocx", "r"), abl_r_nolag=mv("abl_nolag", "r"),
             abl_r_nosync=mv("abl_nosync", "r"), abl_r_l1=mv("abl_l1loss", "r"), abl_r_nopri=mv("abl_nopriors", "r"),
             abl_f_full=mv("main_pulsar", "foot_mae_ms"), abl_f_nocx=mv("abl_nocx", "foot_mae_ms"), abl_f_nolag=mv("abl_nolag", "foot_mae_ms"),
             abl_f_nosync=mv("abl_nosync", "foot_mae_ms"), abl_f_nopri=mv("abl_nopriors", "foot_mae_ms"))

# ------------------------------------------------------------------ sensitivity (folds 0-2) and offsets
sens = []
for lab, pat in (("K=4", "sensK4_pulsar"), ("K=8", "sensK8_pulsar"), ("K=16", "main_pulsar"), ("w=3", "main_pulsar"), ("w=6", "sensW6_pulsar")):
    df = A.load(f"{pat}_f[012]_s0_metrics.csv")
    if len(df):
        sens.append((lab, float(A.per_subject(df).r.mean())))
TB["sens"] = sens
offs = []
for m, nm in (("pulsar", "PULSAR"), ("cascade", "Cascade U-Net")):
    a_ = A.load(f"main_{m}_f[012]_s0_metrics.csv"); b_ = A.load(f"offset120_{m}_f[012]_s0_metrics.csv")
    if len(a_) and len(b_):
        offs.append((nm, float(A.per_subject(a_).foot_mae_ms.mean()), float(A.per_subject(b_).foot_mae_ms.mean()),
                     float(A.per_subject(a_).r.mean()), float(A.per_subject(b_).r.mean())))
TB["offsets"] = offs

# ------------------------------------------------------------------ protocol optimism
opt = []
wl = pd.read_csv(os.path.join(O, "posthoc_entropy.csv"))
S["r_pul_win"] = f2(wl.r.mean())
for m, nm in (("cascade", "Cascade U-Net"), ("pulsar", "PULSAR")):
    sd = A.load(f"main_{m}_f*_s0_metrics.csv")
    opt.append(["Subject-disjoint (deployment)", nm, f"{sd.r.mean():.2f}", f"{sd.foot_mae_ms.mean():.1f}", f"{100 * sd.foot_rate.mean():.1f}", f"{sd.hr_mae.mean():.1f}"])
    pf = os.path.join(O, f"pooled_{m}_s0_metrics.csv")
    if os.path.exists(pf):
        p_ = pd.read_csv(pf)
        opt.append(["Pooled 80/20, copies before split", nm, f"{p_.r.mean():.2f}", f"{p_.foot_mae_ms.mean():.1f}", f"{100 * p_.foot_rate.mean():.1f}", f"{p_.hr_mae.mean():.1f}"])
        S[f"r_pooled_{'pul' if m == 'pulsar' else 'cas'}"] = f2(p_.r.mean())
        S[f"r_sd_{'pul' if m == 'pulsar' else 'cas'}"] = f2(sd.r.mean())
for pat, nm in (("oracle_cascade", "Oracle, window-level alignment"), ("oraclesessabs_cascade", "Oracle, session-level alignment")):
    d_ = A.load(f"{pat}_f*_s0_metrics.csv")
    if len(d_):
        nf = d_.fold.nunique()
        opt.append([f"{nm} ({nf} fold{'s' if nf > 1 else ''}), vs aligned ref.", "Cascade U-Net", f"{d_.aligned_r.mean():.2f}", f"{d_.aligned_foot_mae_ms.mean():.1f}", f"{100 * d_.aligned_foot_rate.mean():.1f}", f"{d_.aligned_hr_mae.mean():.1f}"])
        opt.append([f"{nm} ({nf} fold{'s' if nf > 1 else ''}), vs recorded ref.", "Cascade U-Net", f"{d_.r.mean():.2f}", f"{d_.foot_mae_ms.mean():.1f}", f"{100 * d_.foot_rate.mean():.1f}", f"{d_.hr_mae.mean():.1f}"])
TB["opt_rows"] = opt
if "r_pooled_pul" in S:
    S["d_pooled_pul"] = f2(S["r_pooled_pul"] - S["r_sd_pul"])
    S["d_pooled"] = f"{S['r_pooled_pul'] - S['r_sd_pul']:.2f} for PULSAR and {S['r_pooled_cas'] - S['r_sd_cas']:.2f} for the Cascade U-Net" if "r_pooled_cas" in S else ""

# ------------------------------------------------------------------ robustness
rb = pd.read_csv(os.path.join(O, "robustness_metrics.csv"))
g = rb.groupby(["variant", "model", "sid"])[["r", "foot_rate", "foot_mae_ms"]].mean().groupby(["variant", "model"]).mean()
for v in ("_snr12", "_snr28", "_mot0", "_mot4"):
    for m in ("pulsar", "unetlstm", "cascade"):
        t = {"pulsar": "pul", "unetlstm": "lstm", "cascade": "cas"}[m]
        S[f"rob{v}_r_{t}"] = f2(g.loc[(v, m), "r"])
        S[f"rob{v}_rate_{t}"] = f2(100 * g.loc[(v, m), "foot_rate"], 1)

# ------------------------------------------------------------------ failure cases
ps_p = ps["PULSAR"]
worst = ps_p.r.nsmallest(5)
scr = pd.read_csv(os.path.join(A.WORK, "subject_screen.csv")).set_index("sid")
S["fail_ids"] = ", ".join(str(int(i)) for i in worst.index)
S["fail_r_max"] = f2(worst.max())
S["fail_motion"] = f2(scr.loc[worst.index, "n_motion"].mean(), 1)
S["fail_snr"] = f2(scr.loc[worst.index, "snr_db"].mean(), 1)
S["all_motion"] = f2(scr.loc[ps_p.index, "n_motion"].mean(), 1)
S["all_snr"] = f2(scr.loc[ps_p.index, "snr_db"].mean(), 1)
S["fail_hr"] = f2(scr.loc[worst.index, "hr"].mean(), 1)
S["all_hr"] = f2(scr.loc[ps_p.index, "hr"].mean(), 1)
rho_snr = st.spearmanr(scr.loc[ps_p.index, "snr_db"], ps_p.r)
rho_mot = st.spearmanr(scr.loc[ps_p.index, "n_motion"], ps_p.r)
rho_hr = st.spearmanr(scr.loc[ps_p.index, "hr"], ps_p.r)
S.update(rho_snr=f2(rho_snr.statistic), p_snr=pmath(rho_snr.pvalue), rho_mot=f2(rho_mot.statistic), p_mot=pmath(rho_mot.pvalue),
         rho_hr=f2(rho_hr.statistic), p_hr=pmath(rho_hr.pvalue))

# ------------------------------------------------------------------ ablation narrative
def holm_p(full_ps, key, metric):
    d_ = A.load(f"{key}_f[012]_s0_metrics.csv")
    return A.compare(full_ps, A.per_subject(d_), [metric])[metric] if len(d_) else None


if abl_vals:
    raw = {k: holm_p(full, k, "r") for k in ("abl_nocx", "abl_nolag", "abl_nosync", "abl_l1loss", "abl_nopriors")}
    ks = [k for k in raw if raw[k] is not None]
    adj = dict(zip(ks, A.holm([raw[k]["p"] for k in ks])))
    def ptxt(k):
        return pmath(adj[k])
    np_ = adj.get("abl_nopriors", 1.0)
    better = abl_vals["abl_nopriors"].r.mean() > abl_vals["main_pulsar"].r.mean() if "abl_nopriors" in abl_vals else False
    pri = (f"removing the lag priors raised correlation to {S['abl_r_nopri']:.3f} (Holm-adjusted $p$ = {ptxt('abl_nopriors')}), so the priors, as weighted here, constrain the lag field more than the data support"
           if (np_ < 0.05 and better) else f"removing the lag priors gave {S['abl_r_nopri']:.3f} (Holm-adjusted $p$ = {ptxt('abl_nopriors')})")
    S["abl_text"] = (
        f"Two components are necessary. Replacing the band-limited soft-DTW objective with the L1-and-derivative loss of the baselines collapsed the output to a near-constant trace ($r$ = {S['abl_r_l1']:.3f}), "
        f"and fixing the lag to one learned constant lowered correlation from {S['abl_r_full']:.3f} to {S['abl_r_nolag']:.3f} and raised foot error from {S['abl_f_full']:.1f} to {S['abl_f_nolag']:.1f} ms "
        f"(Holm-adjusted $p$ = {ptxt('abl_l1loss')} and {ptxt('abl_nolag')}). "
        f"Three components were not supported. A free convolutional decoder trained with the same objective reached {S['abl_r_nosync']:.3f} (foot error {S['abl_f_nosync']:.1f} ms; $p$ = {ptxt('abl_nosync')}), "
        f"a real-valued encoder on the same in-phase and quadrature channels reached {S['abl_r_nocx']:.3f} ({S['abl_f_nocx']:.1f} ms; $p$ = {ptxt('abl_nocx')}), and {pri}. "
        "The main configuration was fixed before any test fold was scored and is reported unchanged; the real-valued encoder and the prior weights would have to be re-selected on independent validation data.")
    S["abl_disc"] = (
        f"The ablations locate most of the gain in the training objective. With pointwise losses on unaligned targets PULSAR collapsed and the cascade U-Net reached {S.get('lt_r_cas_l1', float('nan')):.2f}; with the band-limited soft-DTW divergence they reached {S['abl_r_full']:.2f} and {S.get('lt_r_cas_sd', float('nan')):.2f} on the same subjects, while U-Net-BiLSTM, whose recurrent bottleneck already tolerated misalignment, gained little (Table {{{{T:abl}}}}). "
        f"Inside the kernel decoder the lag field is indispensable, because a constant lag forces every subject and every heart rate onto one kernel placement; a free decoder sidesteps this by learning the delay implicitly in its filters, at similar accuracy. "
        "The complex encoder and the sparse-onset design did not add measurable value on this benchmark, which is consistent with the near-constant onset intensity seen in Fig. {{F:mech}}.")

# ------------------------------------------------------------------ loss transfer
lt_rows, lt_bits = [], []
for m, nm in (("unetlstm", "U-Net-BiLSTM"), ("cascade", "Cascade U-Net")):
    a_ = A.load(f"main_{m}_f[012]_s0_metrics.csv"); b_ = A.load(f"sdtwloss_{m}_f[012]_s0_metrics.csv")
    if len(a_) and len(b_):
        pa, pb = A.per_subject(a_), A.per_subject(b_)
        c = A.compare(pb, pa, ["r", "foot_mae_ms"])
        lt_rows.append([f"{nm}, L1 + derivative", f"{pa.r.mean():.3f}", f"{pa.foot_mae_ms.mean():.1f}", f"{100 * pa.foot_rate.mean():.1f}", "-", "-"])
        lt_rows.append([f"{nm}, soft-DTW", f"{pb.r.mean():.3f}", f"{pb.foot_mae_ms.mean():.1f}", f"{100 * pb.foot_rate.mean():.1f}", pmath(c["r"]["p"]), pmath(c["foot_mae_ms"]["p"])])
        tg = "lstm" if m == "unetlstm" else "cas"
        S[f"lt_r_{tg}_l1"] = f2(pa.r.mean()); S[f"lt_r_{tg}_sd"] = f2(pb.r.mean())
        S[f"lt_f_{tg}_l1"] = f2(pa.foot_mae_ms.mean(), 1); S[f"lt_f_{tg}_sd"] = f2(pb.foot_mae_ms.mean(), 1)
        S[f"lt_p_{tg}"] = pmath(c["r"]["p"])
        lt_bits.append(f"{nm} moved from {pa.r.mean():.3f} to {pb.r.mean():.3f} in correlation ($p$ = {pmath(c['r']['p'])}) and from {pa.foot_mae_ms.mean():.1f} to {pb.foot_mae_ms.mean():.1f} ms in foot error ($p$ = {pmath(c['foot_mae_ms']['p'])})")
if lt_rows:
    TB["abl_rows"] = TB.get("abl_rows", []) + [["Loss transfer to baselines", "", "", "", "", ""]] + lt_rows
    S["abl_disc"] = (
        f"The ablations locate most of the gain in the training objective. With pointwise losses on unaligned targets PULSAR collapsed and the cascade U-Net reached {S['lt_r_cas_l1']:.2f}; with the band-limited soft-DTW divergence they reached {S['abl_r_full']:.2f} and {S['lt_r_cas_sd']:.2f} on the same subjects, while U-Net-BiLSTM, whose recurrent bottleneck already tolerated misalignment, gained little ({S['lt_r_lstm_l1']:.2f} to {S['lt_r_lstm_sd']:.2f}; Table {{{{T:abl}}}}). "
        "Inside the kernel decoder the lag field is indispensable, because a constant lag forces every subject and every heart rate onto one kernel placement; a free decoder sidesteps this by learning the delay implicitly in its filters, at similar accuracy. "
        "The complex encoder and the sparse-onset design did not add measurable value on this benchmark, which is consistent with the near-constant onset intensity seen in Fig. {{F:mech}}.")
    S["lt_text"] = ("To test whether the objective alone explains PULSAR's advantage, the two strongest baselines were retrained on folds 1 to 3 with the same soft-DTW objective (lower rows of Table {{T:abl}}). "
                    + "; ".join(lt_bits) + ". Uncorrected Wilcoxon $p$-values are given for these two exploratory comparisons.")

# ------------------------------------------------------------------ alignment diagnostic
import train as T  # noqa: E402
diag = []
for sid in [x for f in Dm.subject_folds() for x in f]:
    D = Dm.load_subject(A.WORK, sid, 16)
    sh = T.session_align(D, 25, True)["oracle_shifts"]
    diag.append((sh[0], sh[1], np.nanmedian(D["lag"])))
diag = np.array(diag)
S["diag_agree"] = int(round(100 * np.mean(np.abs(diag[:, 0] - diag[:, 1]) <= 2)))
S["diag_bound"] = int(round(100 * np.mean(np.abs(diag[:, :2]) >= 25)))
S["diag_r"] = f2(np.corrcoef(diag[:, :2].mean(1), diag[:, 2])[0, 1])
if "r_pooled_pul" in S:
    ow = A.load("oracle_cascade_f*_s0_metrics.csv"); os_ = A.load("oraclesessabs_cascade_f*_s0_metrics.csv")
    S["optimism_text"] = (
        f"Table {{{{T:opt}}}} answers RQ3 with the same architectures under different protocols. Under the pooled protocol of Radio-PPG, with noisy copies of each window created before a random split, PULSAR's window-level correlation rose from {S['r_sd_pul']:.2f} to {S['r_pooled_pul']:.2f} and the Cascade U-Net's from {S['r_sd_cas']:.2f} to {S['r_pooled_cas']:.2f}, "
        "with matching drops in foot error and heart-rate error. "
        f"Reference-based alignment could not be reproduced in a usable form. The shift that maximises the inner product between the chest-band component and the PPG was ambiguous by whole beats: with Radio-PPG's signed criterion and a ±0.5 s search, the two sessions of one subject agreed within 40 ms in only {S['diag_agree']}% of subjects, {S['diag_bound']}% of shifts sat on the search boundary, and the session shifts were unrelated to the true lag ($r$ = {S['diag_r']:.2f}). "
        f"Trained on such targets, the Cascade U-Net produced near-constant outputs whether alignment was applied per window ({ow.fold.nunique()} folds) or per session (1 fold), even when scored against its own aligned reference. "
        "On this benchmark the optimism of the published protocol therefore comes from pooling, and reference alignment adds a failure mode rather than accuracy.")

# ------------------------------------------------------------------ robustness narrative and caption
if TB.get("sens") and TB.get("offsets"):
    sd_ = dict(TB["sens"]); of_ = {o[0]: o for o in TB["offsets"]}
    S["robust_text"] = (
        f"Fig. {{{{F:robust}}}} covers RQ4. Lowering the channel SNR from 28 to 12 dB reduced PULSAR's correlation from {S['rob_snr28_r_pul']:.2f} to {S['rob_snr12_r_pul']:.2f}, and the other models fell in parallel; "
        f"PULSAR kept the highest correlation and detection rate at every level, and at 12 dB it still matched {S['rob_snr12_rate_pul']:.1f}% of feet against {S['rob_snr12_rate_lstm']:.1f}% for U-Net-BiLSTM and {S['rob_snr12_rate_cas']:.1f}% for the Cascade U-Net. "
        "Because a kernel decoder emits a pulse train even from weak input, part of this low-SNR advantage may come from chance matches within the 150 ms tolerance. "
        f"Raising the motion-burst rate from 0 to 4 per minute lowered PULSAR's correlation from {S['rob_mot0_r_pul']:.2f} to {S['rob_mot4_r_pul']:.2f}, a smaller effect than channel noise. "
        f"In retraining experiments on folds 1 to 3, using 4 or 8 subcarriers gave correlations of {sd_.get('K=4', float('nan')):.2f} and {sd_.get('K=8', float('nan')):.2f} against {sd_.get('K=16', float('nan')):.2f} for 16, and widening the soft-DTW band to $w=6$ (120 ms) gave {sd_.get('w=6', float('nan')):.2f}. "
        f"Training with acquisition offsets of up to ±160 ms, well beyond the 60 ms band, changed PULSAR's foot error from {of_['PULSAR'][1]:.1f} to {of_['PULSAR'][2]:.1f} ms and its correlation from {of_['PULSAR'][3]:.2f} to {of_['PULSAR'][4]:.2f}, whereas the Cascade U-Net's correlation fell from {of_['Cascade U-Net'][3]:.2f} to {of_['Cascade U-Net'][4]:.2f} (foot error {of_['Cascade U-Net'][1]:.1f} to {of_['Cascade U-Net'][2]:.1f} ms). "
        "The pointwise loss of the baseline turns clock offsets into label noise, while the soft-DTW objective with a latent lag absorbs part of them.")
    S["robust_caption"] = ("Sensitivity and robustness. (a) Test-time channel SNR and (b) motion-burst rate, models of the main comparison without retraining (means over 52 subjects, bars 95% bootstrap CI). "
                           "(c) PULSAR retrained with $K$ subcarriers or soft-DTW band $w$ (folds 1 to 3, 32 subjects; grey bars $K$, dark bars $w$). "
                           "(d) Zero-lag correlation after training with the standard ±40 ms or with ±160 ms acquisition offsets (folds 1 to 3).")

# ------------------------------------------------------------------ failure cases text
S["fail_text"] = (f"The five subjects with the lowest PULSAR correlation (subjects {S['fail_ids']}; $r\\le$ {S['fail_r_max']:.2f}) had on average {S['fail_motion']} motion bursts, an SNR of {S['fail_snr']} dB and a heart rate of {S['fail_hr']} bpm, against {S['all_motion']}, {S['all_snr']} dB and {S['all_hr']} bpm for the cohort. "
                  f"Across subjects, correlation was not significantly associated with channel SNR (Spearman $\\rho$ = {S['rho_snr']:.2f}, $p$ = {S['p_snr']}), motion bursts ($\\rho$ = {S['rho_mot']:.2f}, $p$ = {S['p_mot']}) or heart rate ($\\rho$ = {S['rho_hr']:.2f}, $p$ = {S['p_hr']}), so within the simulated operating range the poor subjects are not explained by these factors alone; their real PPG morphology, with low-amplitude or irregular pulses, is the more likely cause and was not modelled in the radio channel.")

# whole-session zero-lag correlation of the subject shown in the mechanism figure
def _session_r(sid=13, session=0):
    import torch, data as Dm, train as T, make_figures as MF
    fold = [i for i, f in enumerate(Dm.subject_folds()) if sid in f][0]
    pul = MF._load_model(f"main_pulsar_f{fold}_s0", "pulsar"); cas = MF._load_model(f"main_cascade_f{fold}_s0", "cascade")
    o, x, y, m, D = T.predict_session(pul, sid, MF.WORK, dict(T.DEFAULT), session=session)
    with torch.no_grad():
        oc = cas(torch.from_numpy(x.real.astype(np.float32)), torch.from_numpy(x.imag.astype(np.float32)), 400)
    yt = y[:, -400:]; yt = ((yt - yt.mean(1, keepdims=True)) / (yt.std(1, keepdims=True) + 1e-6)).reshape(-1)
    return (np.corrcoef(MF._stitch(o, "y"), yt)[0, 1], np.corrcoef(oc["y"][:, -400:].numpy().reshape(-1), yt)[0, 1])
_rp, _rc = _session_r()
S["sess_r_pul"] = f"{_rp:.2f}"; S["sess_r_cas"] = f"{_rc:.2f}"
json.dump(S, open(os.path.join(OUTDIR, "stats.json"), "w"), indent=1)
# robustness table: subject-mean r / foot error / detection rate per test-time variant
_rob = pd.read_csv(os.path.join(A.OUT, "robustness_metrics.csv"))
_order = ["_snr12", "_snr16", "_snr20", "_snr24", "_snr28", "_mot0", "_mot1", "_mot2", "_mot4"]
TB["robust_rows"] = []
for v in _order:
    lab = ("SNR " + v[4:] + " dB") if v.startswith("_snr") else (v[4:] + " bursts/min")
    row = [lab]
    for mname in ("pulsar", "unetlstm", "cascade"):
        g = _rob[(_rob.model == mname) & (_rob.variant == v)].groupby("sid")[["r", "foot_mae_ms", "foot_rate"]].mean()
        row += [f"{g.r.mean():.2f}", f"{g.foot_mae_ms.mean():.1f}", f"{100 * g.foot_rate.mean():.1f}"]
    TB["robust_rows"].append(row)
# per-fold zero-lag r of the main comparison (seed 0)
TB["fold_rows"] = []
_folds = Dm.subject_folds() if "Dm" in globals() else __import__("data").subject_folds()
for mname in ("pulsar", "unetlstm", "cascade", "dctmlp"):
    row = [{"pulsar": "PULSAR", "unetlstm": "U-Net-BiLSTM", "cascade": "Cascade U-Net", "dctmlp": "DCT-MLP"}[mname]]
    vals = []
    for f in range(5):
        fn = os.path.join(A.OUT, f"main_{mname}_f{f}_s0_metrics.csv")
        d = pd.read_csv(fn).groupby("sid").r.mean()
        vals.append(d.mean()); row.append(f"{d.mean():.2f}")
    row.append(f"{np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f}")
    TB["fold_rows"].append(row)
TB["fold_sizes"] = [len(f) for f in _folds]
json.dump(TB, open(os.path.join(OUTDIR, "tables.json"), "w"), indent=1)
print(json.dumps(S, indent=0))
