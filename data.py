"""
data.py
Subject-disjoint windowing of the cached semi-synthetic Radio-PPG benchmark.
Augmentation is applied only to training windows, after partitioning.
"""
import os
import numpy as np
import torch

FS = 50
T_OUT = 400            # 8-s target segment
CTX = 96               # 1.92-s leading radio context
T_IN = T_OUT + CTX
SESSION = 12000        # 4-min session at 50 Hz
EXCLUDE = {3}          # beat association below 85 % (see subject_screen.csv)


def load_subject(cache, sid, K=16, tag=""):
    D = dict(np.load(os.path.join(cache, f"bidmc{sid:02d}{tag}.npz"), allow_pickle=True))
    Q = D["Q"]
    if K < Q.shape[0]:
        sel = np.round(np.linspace(0, Q.shape[0] - 1, K)).astype(int)
        Q = Q[sel]
    D["Q"] = Q
    return D


def norm_radio(q):
    """Per-subcarrier complex scaling by window RMS: preserves phase."""
    s = np.sqrt(np.mean(np.abs(q) ** 2, axis=1, keepdims=True)) + 1e-8
    return q / s


def zs(y):
    return (y - y.mean()) / (y.std() + 1e-6)


def window_starts(stride, n=SESSION):
    """Target-segment start indices inside one session (context taken from the same session)."""
    return np.arange(CTX, n - T_OUT + 1, stride)


def make_windows(D, stride, sessions=(0, 1), extra_offset_s=0.0, rng=None, aligned_shift=None):
    Q, y = D["Q"], D["y"]
    X, Y, meta = [], [], []
    for s in sessions:
        base = s * SESSION
        ys = y[base:base + SESSION]
        if extra_offset_s and rng is not None:
            sh = rng.uniform(-extra_offset_s, extra_offset_s)
            t = np.arange(SESSION) / FS
            ys = np.interp(t - sh, t, ys, left=ys[0], right=ys[-1])
        for st in window_starts(stride):
            a = base + st - CTX
            q = norm_radio(Q[:, a:a + T_IN])
            yy = ys[st - CTX:st + T_OUT]
            X.append(q.astype(np.complex64))
            Y.append(zs(yy))
            meta.append((s, st))
    return np.stack(X), np.stack(Y).astype(np.float32), np.array(meta)


class WinSet(torch.utils.data.Dataset):
    def __init__(self, X, Y, augment=False, seed=0):
        self.X, self.Y, self.aug = X, Y, augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        q = self.X[i]
        if self.aug:
            q = q * np.exp(1j * self.rng.uniform(0, 2 * np.pi)) * self.rng.uniform(0.8, 1.25)
            q = q + 0.1 * (self.rng.normal(size=q.shape) + 1j * self.rng.normal(size=q.shape)) / np.sqrt(2)
        return (torch.from_numpy(q.real.astype(np.float32)), torch.from_numpy(q.imag.astype(np.float32)),
                torch.from_numpy(self.Y[i]))


def subject_folds(n_folds=5, seed=7):
    sids = np.array([s for s in range(1, 54) if s not in EXCLUDE])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(sids)
    return [sorted(perm[i::n_folds].tolist()) for i in range(n_folds)]
