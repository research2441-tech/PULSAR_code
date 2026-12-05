"""
train.py
Training and subject-level evaluation for PULSAR and the comparison models.
"""
import time
import numpy as np
import torch
import torch.nn.functional as F

import data as Dm
from models import build
from softdtw import soft_dtw_divergence
from metrics import session_metrics, lag_estimates

DT = 1.0 / Dm.FS

DEFAULT = dict(K=16, epochs=25, lr=1e-3, wd=1e-4, batch=32, stride=300, patience=5,
               gamma=0.1, band=3, lam_d=0.5, lam_raw=0.5, lam_tv=1.0, lam_mono=1.0, lam_sp=0.05,
               loss="sdtw", lam1=1.0, lam2=1.0, extra_offset=0.0, oracle=False, seed=0, threads=1)


# ------------------------------------------------------------------ losses
def l1_deriv(yh, y, lam1, lam2):
    d1h, d1 = torch.diff(yh, 1), torch.diff(y, 1)
    d2h, d2 = torch.diff(yh, 2), torch.diff(y, 2)
    return F.l1_loss(yh, y) + lam1 * F.l1_loss(d1h, d1) + lam2 * F.l1_loss(d2h, d2)


def pulsar_loss(out, y, cfg, n):
    yh = out["y"][:, -n:]
    yt = y[:, -n:]
    if cfg["loss"] == "sdtw":
        L = soft_dtw_divergence(yh, yt, cfg["gamma"], cfg["band"]).mean()
        L = L + cfg["lam_d"] * soft_dtw_divergence(5 * torch.diff(yh, 1), 5 * torch.diff(yt, 1), cfg["gamma"], cfg["band"]).mean()
        if "y_raw" in out:
            L = L + cfg["lam_raw"] * soft_dtw_divergence(out["y_raw"][:, -n:], yt, cfg["gamma"], cfg["band"]).mean()
    else:
        L = l1_deriv(yh, yt, cfg["lam1"], cfg["lam2"])
        if "y_raw" in out:
            L = L + cfg["lam_raw"] * l1_deriv(out["y_raw"][:, -n:], yt, cfg["lam1"], cfg["lam2"])
    tau, e = out["tau"], out["e"]
    dtau = torch.diff(tau, 1)
    R_tv = (dtau.abs() / DT).mean()
    R_mono = (F.relu(-(DT + dtau)) / DT).mean()
    R_sp = (e.mean(1) / (torch.sqrt((e ** 2).mean(1)) + 1e-6)).mean()
    parts = dict(fit=L.item(), tv=R_tv.item(), mono=R_mono.item(), sp=R_sp.item())
    return L + cfg["lam_tv"] * R_tv + cfg["lam_mono"] * R_mono + cfg["lam_sp"] * R_sp, parts


def baseline_loss(out, y, cfg, n):
    yt = y[:, -n:]
    if cfg.get("baseline_sdtw"):
        yh = out["y"][:, -n:]
        L = soft_dtw_divergence(yh, yt, cfg["gamma"], cfg["band"]).mean()
        L = L + cfg["lam_d"] * soft_dtw_divergence(5 * torch.diff(yh, 1), 5 * torch.diff(yt, 1), cfg["gamma"], cfg["band"]).mean()
        return L, {}
    L = l1_deriv(out["y"][:, -n:], yt, cfg["lam1"], cfg["lam2"])
    if "y_approx" in out:
        L = L + l1_deriv(out["y_approx"][:, -n:], yt, cfg["lam1"], cfg["lam2"])
        for a in out["aux"]:
            f = y.shape[1] // a.shape[1]
            ya = F.avg_pool1d(y[:, None], f).squeeze(1)
            na = n // f
            L = L + 0.25 * F.l1_loss(a[:, -na:], ya[:, -na:])
    return L, {}


# ------------------------------------------------------------------ oracle alignment (reference-dependent)
def radio_proxy(q):
    """First principal component of the cardiac-band CFR (used only by the oracle protocol)."""
    import scipy.signal as ss
    b, a = ss.butter(3, [0.7 / 25, 3.5 / 25], "band")
    Z = np.concatenate([q.real, q.imag], 0)
    Z = ss.filtfilt(b, a, Z, axis=1)
    u, s, vt = np.linalg.svd(Z - Z.mean(1, keepdims=True), full_matrices=False)
    return vt[0]


def oracle_align(X, Y, D, meta, max_shift=25):
    """Template matching against the reference PPG (Eq. (1) of the Radio-PPG pipeline)."""
    Ya = np.empty_like(Y)
    shifts = []
    for i, (q, (s, st)) in enumerate(zip(X, meta)):
        p = radio_proxy(q)[-Dm.T_OUT:]
        p = (p - p.mean()) / (p.std() + 1e-8)
        ys = D["y"][s * Dm.SESSION:(s + 1) * Dm.SESSION]
        best, bs = -np.inf, 0
        for sh in range(-max_shift, max_shift + 1):
            a = st + sh
            if a < 0 or a + Dm.T_OUT > len(ys):
                continue
            seg = ys[a:a + Dm.T_OUT]
            v = abs(np.dot((seg - seg.mean()) / (seg.std() + 1e-8), p))
            if v > best:
                best, bs = v, sh
        a0 = st + bs - Dm.CTX
        a0 = min(max(a0, 0), len(ys) - Dm.T_IN)
        Ya[i] = Dm.zs(ys[a0:a0 + Dm.T_IN])
        shifts.append(bs)
    return Ya, np.array(shifts)


def session_align(D, max_shift=25, signed=True):
    """Session-level oracle: one shift per 4-min session maximising the inner product between the
    session's radio proxy and the reference PPG (the recording-level alignment of Radio-PPG)."""
    import scipy.signal as ss
    D = dict(D)
    y = D["y"].copy()
    b, a = ss.butter(3, [0.7 / 25, 3.5 / 25], "band")
    shifts = []
    for s in (0, 1):
        sl = slice(s * Dm.SESSION, (s + 1) * Dm.SESSION)
        q = D["Q"][:, sl]
        Z = ss.filtfilt(b, a, np.concatenate([q.real, q.imag], 0), axis=1)
        u, sv, vt = np.linalg.svd(Z - Z.mean(1, keepdims=True), full_matrices=False)
        p = (vt[0] - vt[0].mean()) / (vt[0].std() + 1e-8)
        if signed:
            import scipy.stats as sst
            if sst.skew(p) < 0:
                p = -p
        ys = y[sl]
        yz = (ys - ys.mean()) / (ys.std() + 1e-8)
        best, bs = -np.inf, 0
        for sh in range(-max_shift, max_shift + 1):
            v = np.dot(p[max_shift:-max_shift], yz[max_shift + sh:len(yz) - max_shift + sh])
            v = v if signed else abs(v)
            if v > best:
                best, bs = v, sh
        y[sl] = np.roll(ys, -bs)
        shifts.append(bs)
    D["y"] = y
    D["oracle_shifts"] = shifts
    return D


# ------------------------------------------------------------------ training
def build_split(sids, cfg, cache, stride, augment_seed=None, tag=""):
    X, Y, M, owner = [], [], [], []
    rng = np.random.default_rng(cfg["seed"] + 11)
    for s in sids:
        D = Dm.load_subject(cache, s, cfg["K"], tag)
        if cfg["oracle"] == "session":
            D = session_align(D)
        x, y, m = Dm.make_windows(D, stride, extra_offset_s=cfg["extra_offset"], rng=rng)
        if cfg["oracle"] is True:
            y, _ = oracle_align(x, y, D, m)
        X.append(x); Y.append(y); M.append(m); owner += [s] * len(x)
    return np.concatenate(X), np.concatenate(Y), np.concatenate(M), np.array(owner)


def run_epoch(model, loader, cfg, opt=None, is_pulsar=True):
    n = Dm.T_OUT
    tot, cnt = 0.0, 0
    model.train(opt is not None)
    for xr, xi, y in loader:
        with torch.set_grad_enabled(opt is not None):
            out = model(xr, xi, n)
            L, _ = (pulsar_loss if is_pulsar else baseline_loss)(out, y, cfg, n)
            if opt is not None:
                opt.zero_grad()
                L.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
        tot += L.item() * len(y); cnt += len(y)
    return tot / cnt


def train_model(name, train_sids, val_sids, cache, cfg_over=None, verbose=False, data=None):
    cfg = dict(DEFAULT, **(cfg_over or {}))
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    if data is None:
        Xtr, Ytr, _, _ = build_split(train_sids, cfg, cache, cfg["stride"])
        Xva, Yva, _, _ = build_split(val_sids, cfg, cache, Dm.T_OUT)
    else:
        Xtr, Ytr, Xva, Yva = data
    tl = torch.utils.data.DataLoader(Dm.WinSet(Xtr, Ytr, augment=True, seed=cfg["seed"]), batch_size=cfg["batch"], shuffle=True, drop_last=True)
    vl = torch.utils.data.DataLoader(Dm.WinSet(Xva, Yva), batch_size=64)
    model = build(name, cfg["K"], Dm.T_IN)
    is_p = name.startswith("pulsar")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    best, best_state, bad, hist = np.inf, None, 0, []
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        tr = run_epoch(model, tl, cfg, opt, is_p)
        va = run_epoch(model, vl, cfg, None, is_p)
        sch.step()
        hist.append((ep, tr, va))
        if verbose:
            print(f"  {name} ep{ep:02d} train {tr:.4f} val {va:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if va < best - 1e-4:
            best, bad = va, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, dict(hist=hist, train_time=time.time() - t0, epochs_run=len(hist), cfg=cfg)


@torch.no_grad()
def evaluate_subject(model, name, sid, cache, cfg, tag=""):
    D = Dm.load_subject(cache, sid, cfg["K"], tag)
    out_rows, lag_rows = [], []
    for s in (0, 1):
        x, y, m = Dm.make_windows(D, Dm.T_OUT, sessions=(s,))
        xr = torch.from_numpy(x.real.astype(np.float32)); xi = torch.from_numpy(x.imag.astype(np.float32))
        o = model(xr, xi, Dm.T_OUT)
        yh = o["y"][:, -Dm.T_OUT:].numpy()
        yt = y[:, -Dm.T_OUT:]
        yt = (yt - yt.mean(1, keepdims=True)) / (yt.std(1, keepdims=True) + 1e-6)
        starts = m[:, 1]
        res = session_metrics(yh, yt, starts + s * Dm.SESSION)
        if cfg["oracle"]:
            if cfg["oracle"] == "session":
                _, ya, _ = Dm.make_windows(session_align(D), Dm.T_OUT, sessions=(s,))
            else:
                ya, _ = oracle_align(x, y, D, m)
            ya = ya[:, -Dm.T_OUT:]
            ya = (ya - ya.mean(1, keepdims=True)) / (ya.std(1, keepdims=True) + 1e-6)
            ra = session_metrics(yh, ya, starts + s * Dm.SESSION)
            res.update({f"aligned_{k}": v for k, v in ra.items()})
        res.update(sid=sid, session=s)
        if name.startswith("pulsar") and o.get("tau") is not None and "y_raw" in o:
            f0 = PULSAR_f0(o)
            on = D["onset"] - s * Dm.SESSION / Dm.FS
            est, tru, oe = lag_estimates(o["e"].numpy(), o["tau"].numpy(), f0, starts, on, D["lag"], Dm.CTX)
            res.update(lag_mae_ms=1000 * np.mean(np.abs(est - tru)) if len(est) else np.nan,
                       lag_est_mean=np.mean(est) if len(est) else np.nan, lag_true_mean=np.mean(tru) if len(tru) else np.nan,
                       onset_err_ms=1000 * np.mean(oe) if len(oe) else np.nan, n_beats=len(est))
            if o["pi"] is not None:
                pi = o["pi"].numpy()
                ent = -(pi * np.log(pi + 1e-9)).sum(1).mean()
                res.update(lag_entropy=ent)
            lag_rows.append(pd_rows(sid, s, est, tru))
        out_rows.append(res)
    return out_rows, lag_rows


def PULSAR_f0(o):
    from models import PULSAR
    return PULSAR.foot_offset(o["sp"]).numpy()


def pd_rows(sid, s, est, tru):
    return [(sid, s, a, b) for a, b in zip(est, tru)]


@torch.no_grad()
def predict_session(model, sid, cache, cfg, session=0, tag=""):
    D = Dm.load_subject(cache, sid, cfg["K"], tag)
    x, y, m = Dm.make_windows(D, Dm.T_OUT, sessions=(session,))
    o = model(torch.from_numpy(x.real.astype(np.float32)), torch.from_numpy(x.imag.astype(np.float32)), Dm.T_OUT)
    return {k: (v.numpy() if torch.is_tensor(v) else v) for k, v in o.items() if k != "sp"}, x, y, m, D
