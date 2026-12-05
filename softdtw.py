"""
softdtw.py
Band-limited soft-DTW divergence (CPU, numba) with an exact analytic backward
pass. Cells (i, j) with |i - j| <= w are stored by diagonal offset o = j - i,
so memory and time scale with T (2w + 1) instead of T^2.
"""
import numpy as np
import torch
from numba import njit

INF = np.inf


@njit(cache=True)
def _fwd(D, gamma, w):
    # D: (B, n+2, 2w+3) banded costs; column c = o + w + 1, o = j - i
    B, n2, W = D.shape
    n = n2 - 2
    R = np.full((B, n + 2, W), INF)
    for b in range(B):
        R[b, 0, w + 1] = 0.0
        for i in range(1, n + 1):
            for o in range(-w, w + 1):
                j = i + o
                if j < 1 or j > n:
                    continue
                c = o + w + 1
                r0 = -R[b, i - 1, c] / gamma          # (i-1, j-1)
                r1 = -R[b, i - 1, c + 1] / gamma      # (i-1, j)
                r2 = -R[b, i, c - 1] / gamma          # (i, j-1)
                rmax = max(max(r0, r1), r2)
                if rmax == -INF:
                    continue
                s = np.exp(r0 - rmax) + np.exp(r1 - rmax) + np.exp(r2 - rmax)
                R[b, i, c] = D[b, i, c] - gamma * (np.log(s) + rmax)
    return R


@njit(cache=True)
def _bwd(D, R, gamma, w):
    B, n2, W = D.shape
    n = n2 - 2
    E = np.zeros((B, n + 2, W))
    for b in range(B):
        for i in range(n + 2):
            for c in range(W):
                if R[b, i, c] == INF:
                    R[b, i, c] = -INF
        R[b, n + 1, w + 1] = R[b, n, w + 1]
        E[b, n + 1, w + 1] = 1.0
        for i in range(n, 0, -1):
            for o in range(w, -w - 1, -1):
                j = i + o
                if j < 1 or j > n:
                    continue
                c = o + w + 1
                rc = R[b, i, c]
                if rc == -INF:
                    continue
                acc = 0.0
                if E[b, i + 1, c - 1] != 0.0:     # (i+1, j)
                    acc += E[b, i + 1, c - 1] * np.exp((R[b, i + 1, c - 1] - rc - D[b, i + 1, c - 1]) / gamma)
                if E[b, i, c + 1] != 0.0:         # (i, j+1)
                    acc += E[b, i, c + 1] * np.exp((R[b, i, c + 1] - rc - D[b, i, c + 1]) / gamma)
                if E[b, i + 1, c] != 0.0:         # (i+1, j+1)
                    acc += E[b, i + 1, c] * np.exp((R[b, i + 1, c] - rc - D[b, i + 1, c]) / gamma)
                E[b, i, c] = acc
    return E


class _SoftDTW(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Dband, gamma, w):
        Dn = Dband.detach().cpu().double().numpy()
        R = _fwd(Dn, gamma, w)
        ctx.save_for_backward(Dband)
        ctx.R, ctx.gamma, ctx.w = R, gamma, w
        n = Dn.shape[1] - 2
        return torch.from_numpy(R[:, n, w + 1].copy()).to(Dband.dtype)

    @staticmethod
    def backward(ctx, g):
        (Dband,) = ctx.saved_tensors
        E = _bwd(Dband.detach().cpu().double().numpy(), ctx.R, ctx.gamma, ctx.w)
        return torch.from_numpy(E).to(Dband.dtype) * g[:, None, None], None, None


def _band_cost(x, y, w):
    B, n = x.shape
    o = torch.arange(-w, w + 1)
    j = torch.arange(n)[:, None] + o[None, :]                     # (n, 2w+1)
    valid = (j >= 0) & (j < n)
    yj = y[:, j.clamp(0, n - 1)]                                  # (B, n, 2w+1)
    Dc = (x[:, :, None] - yj) ** 2 * valid
    pad = torch.zeros(B, n + 2, 2 * w + 3, dtype=x.dtype)
    pad[:, 1:n + 1, 1:2 * w + 2] = Dc
    return pad


def soft_dtw(x, y, gamma=0.1, band=3):
    """x, y: (B, T) univariate sequences of equal length. Returns (B,) band-limited soft-DTW."""
    return _SoftDTW.apply(_band_cost(x, y, band), gamma, band)


def soft_dtw_divergence(x, y, gamma=0.1, band=3):
    """Soft-DTW divergence, normalised per sample; the constant self-term of y is dropped
    from the computation graph but kept in the value."""
    T = x.shape[1]
    with torch.no_grad():
        syy = soft_dtw(y, y, gamma, band)
    v = soft_dtw(x, y, gamma, band) - 0.5 * soft_dtw(x, x, gamma, band) - 0.5 * syy
    return v / T
