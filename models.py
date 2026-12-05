"""
models.py
PULSAR and the comparison models. All models receive the same complex CFR
window x (B, K, T_in) given as (real, imag) and return a PPG estimate of length
T_in; losses and metrics use the last T_OUT samples only.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

FS = 50
DT = 1.0 / FS


# ----------------------------------------------------------------- utilities
def zscore_tail(y, n_out):
    t = y[:, -n_out:]
    return (y - t.mean(1, keepdim=True)) / (t.std(1, keepdim=True) + 1e-5)


class ComplexConv1d(nn.Module):
    def __init__(self, cin, cout, k, dilation=1):
        super().__init__()
        pad = dilation * (k - 1) // 2
        self.r = nn.Conv1d(cin, cout, k, padding=pad, dilation=dilation, bias=False)
        self.i = nn.Conv1d(cin, cout, k, padding=pad, dilation=dilation, bias=False)
        s = 1.0 / math.sqrt(2 * cin * k)
        nn.init.normal_(self.r.weight, 0, s)
        nn.init.normal_(self.i.weight, 0, s)

    def forward(self, xr, xi):
        return self.r(xr) - self.i(xi), self.r(xi) + self.i(xr)


class ModReLU(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(1, c, 1))

    def forward(self, zr, zi):
        mag = torch.sqrt(zr ** 2 + zi ** 2 + 1e-8)
        g = F.relu(mag + self.b) / mag
        return zr * g, zi * g


class TCNBlock(nn.Module):
    def __init__(self, c, k, d):
        super().__init__()
        p = d * (k - 1) // 2
        self.c1 = nn.Conv1d(c, c, k, padding=p, dilation=d)
        self.c2 = nn.Conv1d(c, c, k, padding=p, dilation=d)
        self.n1 = nn.GroupNorm(8, c)
        self.n2 = nn.GroupNorm(8, c)

    def forward(self, x):
        h = F.gelu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return F.gelu(x + h)


# ----------------------------------------------------------------- PULSAR
class PULSAR(nn.Module):
    """
    Reference-free radio-to-PPG translation.
      (i)  complex subcarrier encoder with a short receptive field -> onset intensity e(t)
      (ii) context TCN -> per-instant lag distribution pi_t(l) and beat morphology
      (iii) beat-synchronous synthesis: every onset impulse emits a foot-anchored
           pulse at its own latent lag, overlap-added on the lag-warped axis.
    Switches reproduce the ablations.
    """

    def __init__(self, K=16, C=24, H=64, n_lag=41, lag_max=0.8, J=96,
                 complex_enc=True, latent_lag=True, beat_sync=True):
        super().__init__()
        self.K, self.n_lag, self.J = K, n_lag, J
        self.complex_enc, self.latent_lag, self.beat_sync = complex_enc, latent_lag, beat_sync
        self.register_buffer("lags", torch.linspace(0, lag_max, n_lag))
        if complex_enc:
            self.cc1 = ComplexConv1d(K, C, 5)
            self.a1 = ModReLU(C)
            self.cc2 = ComplexConv1d(C, C, 5)
            self.a2 = ModReLU(C)
            fdim = 3 * C
        else:
            self.rc1 = nn.Conv1d(2 * K, 2 * C, 5, padding=2)
            self.rc2 = nn.Conv1d(2 * C, 3 * C, 5, padding=2)
            fdim = 3 * C
        self.onset = nn.Sequential(nn.Conv1d(fdim, 32, 1), nn.GELU(), nn.Conv1d(32, 1, 1))
        self.ctx_in = nn.Conv1d(fdim, H, 1)
        self.tcn = nn.Sequential(*[TCNBlock(H, 5, d) for d in (1, 2, 4, 8)])
        if latent_lag:
            self.lag_head = nn.Conv1d(H, n_lag, 1)
        else:
            self.lag_const = nn.Parameter(torch.tensor(0.0))
        self.shape_head = nn.Linear(H, 6)
        if beat_sync:
            self.refine = nn.Sequential(nn.Conv1d(2, 16, 5, padding=2), nn.GELU(), nn.Conv1d(16, 1, 5, padding=2))
        else:
            self.dec = nn.Sequential(TCNBlock(H, 5, 1), TCNBlock(H, 5, 2), nn.Conv1d(H, 1, 1))

    # ---- foot-anchored two-wave pulse (gamma kernels, zero for u < 0)
    @staticmethod
    def _gamma(u, k, th):
        u = torch.clamp(u, min=0.0)
        km1 = k - 1.0
        peak = torch.exp(km1 * torch.log(km1 + 1e-6) - km1)
        v = torch.exp(km1 * torch.log(u / th + 1e-8) - u / th) / peak
        return torch.where(u > 0, v, torch.zeros_like(v))

    def shape_params(self, h):
        p = self.shape_head(h.mean(-1))
        s = torch.sigmoid(p)
        return dict(k1=1.5 + 2.5 * s[:, 0], th1=0.03 + 0.09 * s[:, 1], a2=0.9 * s[:, 2],
                    k2=1.5 + 3.5 * s[:, 3], th2=0.05 + 0.15 * s[:, 4], d2=0.12 + 0.33 * s[:, 5])

    @staticmethod
    def foot_offset(sp):
        """Intersecting-tangent foot of the systolic gamma wave relative to its origin (s)."""
        k, th = sp["k1"], sp["th1"]
        km1 = k - 1.0
        u = th * (km1 - torch.sqrt(km1))
        u = torch.clamp(u, min=1e-4)
        g = torch.exp(km1 * torch.log(u / th) - u / th)
        dg = g * (km1 / u - 1.0 / th)
        return u - g / (dg + 1e-8)

    def features(self, xr, xi):
        if self.complex_enc:
            zr, zi = self.a1(*self.cc1(xr, xi))
            zr, zi = self.a2(*self.cc2(zr, zi))
            return torch.cat([torch.sqrt(zr ** 2 + zi ** 2 + 1e-8), zr, zi], 1)
        h = F.gelu(self.rc1(torch.cat([xr, xi], 1)))
        return F.gelu(self.rc2(h))

    def forward(self, xr, xi, n_out):
        B, _, T = xr.shape
        f = self.features(xr, xi)
        e = F.softplus(self.onset(f)).squeeze(1)                      # (B, T) onset intensity
        h = self.tcn(self.ctx_in(f))
        if self.latent_lag:
            pi = torch.softmax(self.lag_head(h), 1)                     # (B, L, T)
            tau = (pi * self.lags[None, :, None]).sum(1)                # (B, T) expected lag (s)
        else:
            pi = None
            tau = (0.4 + 0.4 * torch.tanh(self.lag_const)).expand(B, T)
        sp = self.shape_params(h)
        out = dict(e=e, tau=tau, pi=pi, sp=sp)
        if not self.beat_sync:
            out["y"] = zscore_tail(self.dec(h).squeeze(1), n_out)
            return out
        j = torch.arange(self.J, device=xr.device, dtype=xr.dtype) * DT   # (J,)
        u = j[None, None, :] - tau[:, :, None]                          # (B, T, J)
        k1, th1, a2, k2, th2, d2 = [sp[n][:, None, None] for n in ("k1", "th1", "a2", "k2", "th2", "d2")]
        pulse = self._gamma(u, k1, th1) + a2 * self._gamma(u - d2, k2, th2)
        contrib = e[:, :, None] * pulse                                  # (B, T, J)
        idx = (torch.arange(T, device=xr.device)[:, None] + torch.arange(self.J, device=xr.device)[None, :]).reshape(-1)
        yr = torch.zeros(B, T + self.J, device=xr.device, dtype=xr.dtype)
        yr = yr.index_add(1, idx, contrib.reshape(B, -1))[:, :T]
        yr = zscore_tail(yr, n_out)
        d = torch.diff(yr, dim=1, prepend=yr[:, :1]) * 5.0
        y = yr + self.refine(torch.stack([yr, d], 1)).squeeze(1)
        out["y_raw"] = yr
        out["y"] = zscore_tail(y, n_out)
        return out


# ----------------------------------------------------------------- baselines
def dct_matrix(N):
    n = torch.arange(N).float()
    k = n[:, None]
    M = torch.cos(math.pi / N * (n[None, :] + 0.5) * k) * math.sqrt(2.0 / N)
    M[0] /= math.sqrt(2.0)
    return M                      # orthonormal DCT-II; inverse is M.T


class DCTMLP(nn.Module):
    """Frequency-domain baseline: DCT of subcarrier magnitudes -> MLP -> inverse DCT."""

    def __init__(self, K, T):
        super().__init__()
        self.register_buffer("M", dct_matrix(T))
        self.net = nn.Sequential(nn.Linear(K * T, 1024), nn.Dropout(0.05), nn.GELU(),
                                 nn.Linear(1024, 512), nn.Dropout(0.1), nn.GELU(),
                                 nn.Linear(512, 512), nn.Dropout(0.1), nn.GELU(),
                                 nn.Linear(512, T))

    def forward(self, xr, xi, n_out):
        mag = torch.sqrt(xr ** 2 + xi ** 2 + 1e-8)
        mag = (mag - mag.mean(-1, keepdim=True)) / (mag.std(-1, keepdim=True) + 1e-5)
        X = mag @ self.M.T
        Y = self.net(X.flatten(1))
        return dict(y=zscore_tail(Y @ self.M, n_out))


class ConvBlock(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.b = nn.Sequential(nn.Conv1d(ci, co, 5, padding=2), nn.BatchNorm1d(co), nn.GELU(),
                               nn.Conv1d(co, co, 5, padding=2), nn.BatchNorm1d(co), nn.GELU())

    def forward(self, x):
        return self.b(x)


class UNet1D(nn.Module):
    def __init__(self, ci, base=16, depth=4, deep_sup=False, bottleneck=None):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.down = nn.ModuleList([ConvBlock(ci if i == 0 else ch[i - 1], ch[i]) for i in range(depth)])
        self.mid = ConvBlock(ch[depth - 1], ch[depth])
        self.bott = bottleneck
        self.up = nn.ModuleList([nn.ConvTranspose1d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([ConvBlock(2 * ch[i], ch[i]) for i in reversed(range(depth))])
        self.out = nn.Conv1d(ch[0], 1, 1)
        self.deep_sup = deep_sup
        if deep_sup:
            self.aux = nn.ModuleList([nn.Conv1d(ch[i], 1, 1) for i in reversed(range(1, depth))])

    def forward(self, x):
        skips = []
        for d in self.down:
            x = d(x)
            skips.append(x)
            x = F.max_pool1d(x, 2)
        x = self.mid(x)
        if self.bott is not None:
            x = self.bott(x)
        aux = []
        for i, (u, d) in enumerate(zip(self.up, self.dec)):
            x = u(x)
            x = d(torch.cat([x, skips[-1 - i]], 1))
            if self.deep_sup and i < len(self.dec) - 1:
                aux.append(self.aux[i](x).squeeze(1))
        return self.out(x).squeeze(1), aux


class MultiResBlock(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        a, b = co // 6, co // 3
        c = co - a - b
        self.c3 = nn.Sequential(nn.Conv1d(ci, a, 3, padding=1), nn.BatchNorm1d(a), nn.GELU())
        self.c5 = nn.Sequential(nn.Conv1d(a, b, 3, padding=1), nn.BatchNorm1d(b), nn.GELU())
        self.c7 = nn.Sequential(nn.Conv1d(b, c, 3, padding=1), nn.BatchNorm1d(c), nn.GELU())
        self.sc = nn.Conv1d(ci, co, 1)
        self.bn = nn.BatchNorm1d(co)

    def forward(self, x):
        a = self.c3(x)
        b = self.c5(a)
        c = self.c7(b)
        return F.gelu(self.bn(torch.cat([a, b, c], 1) + self.sc(x)))


class ResPath(nn.Module):
    def __init__(self, c, n):
        super().__init__()
        self.layers = nn.ModuleList([nn.Conv1d(c, c, 3, padding=1) for _ in range(n)])
        self.short = nn.ModuleList([nn.Conv1d(c, c, 1) for _ in range(n)])

    def forward(self, x):
        for l, s in zip(self.layers, self.short):
            x = F.gelu(l(x) + s(x))
        return x


class MultiResUNet1D(nn.Module):
    def __init__(self, ci, base=16, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.down = nn.ModuleList([MultiResBlock(ci if i == 0 else ch[i - 1], ch[i]) for i in range(depth)])
        self.paths = nn.ModuleList([ResPath(ch[i], depth - i) for i in range(depth)])
        self.mid = MultiResBlock(ch[depth - 1], ch[depth])
        self.up = nn.ModuleList([nn.ConvTranspose1d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([MultiResBlock(2 * ch[i], ch[i]) for i in reversed(range(depth))])
        self.out = nn.Conv1d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for d, p in zip(self.down, self.paths):
            x = d(x)
            skips.append(p(x))
            x = F.max_pool1d(x, 2)
        x = self.mid(x)
        for i, (u, d) in enumerate(zip(self.up, self.dec)):
            x = d(torch.cat([u(x), skips[-1 - i]], 1))
        return self.out(x).squeeze(1)


class CascadeUNet(nn.Module):
    """Approximation U-Net with deep supervision followed by a MultiRes refinement U-Net."""

    def __init__(self, K):
        super().__init__()
        self.approx = UNet1D(2 * K, base=8, depth=4, deep_sup=True)
        self.refine = MultiResUNet1D(1, base=12, depth=4)

    def forward(self, xr, xi, n_out):
        a, aux = self.approx(torch.cat([xr, xi], 1))
        r = self.refine(a[:, None])
        return dict(y=zscore_tail(r, n_out), y_approx=zscore_tail(a, n_out), aux=aux)


class BiLSTMBott(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.lstm = nn.LSTM(c, c // 2, batch_first=True, bidirectional=True)

    def forward(self, x):
        h, _ = self.lstm(x.transpose(1, 2))
        return h.transpose(1, 2)


class UNetBiLSTM(nn.Module):
    def __init__(self, K):
        super().__init__()
        self.net = UNet1D(2 * K, base=16, depth=3, bottleneck=BiLSTMBott(128))

    def forward(self, xr, xi, n_out):
        y, _ = self.net(torch.cat([xr, xi], 1))
        return dict(y=zscore_tail(y, n_out))


class ConvTransformer(nn.Module):
    """Patch transformer: stride-4 convolutional stem, self-attention over T/4 tokens, transposed-conv upsampling."""

    def __init__(self, K, T, d=64, layers=3, heads=4, patch=4):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(2 * K, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, d, patch, stride=patch))
        self.pos = nn.Parameter(torch.zeros(1, T // patch, d))
        nn.init.normal_(self.pos, 0, 0.02)
        el = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(el, layers)
        self.up = nn.ConvTranspose1d(d, d // 2, patch, stride=patch)
        self.head = nn.Sequential(nn.GELU(), nn.Conv1d(d // 2, 1, 5, padding=2))

    def forward(self, xr, xi, n_out):
        h = self.stem(torch.cat([xr, xi], 1)).transpose(1, 2) + self.pos
        h = self.enc(h).transpose(1, 2)
        return dict(y=zscore_tail(self.head(self.up(h)).squeeze(1), n_out))


def build(name, K, T_in):
    if name.startswith("pulsar"):
        flags = dict(complex_enc="nocx" not in name, latent_lag="nolag" not in name, beat_sync="nosync" not in name)
        return PULSAR(K=K, **flags)
    return {"dctmlp": lambda: DCTMLP(K, T_in), "cascade": lambda: CascadeUNet(K),
            "unetlstm": lambda: UNetBiLSTM(K), "transformer": lambda: ConvTransformer(K, T_in)}[name]()
