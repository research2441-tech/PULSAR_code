"""Fig. 1: PULSAR system architecture (grayscale). Box geometry is explicit; a checker
asserts that no two boxes overlap and that every box keeps a minimum gap to its neighbours."""
import itertools
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FS = 7.2
plt.rcParams.update({"font.family": "DejaVu Serif", "mathtext.fontset": "dejavuserif", "font.size": FS})

W, H = 7.2, 2.86
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

boxes = {}


def box(name, x, y, w, h, text, fill="#FFFFFF", lw=0.9, ls="-", bold_title=None):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.05", fc=fill, ec="black", lw=lw, ls=ls)
    ax.add_patch(p)
    if bold_title:
        ax.text(x + w / 2, y + h - 0.075, bold_title, ha="center", va="top", fontsize=FS, fontweight="bold")
        ax.text(x + w / 2, y + h / 2 - 0.09, text, ha="center", va="center", fontsize=FS - 0.6, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=FS - 0.4, linespacing=1.25)
    boxes[name] = (x, y, w, h)


def anchor(name, side, frac=0.5):
    x, y, w, h = boxes[name]
    return {"l": (x, y + h * frac), "r": (x + w, y + h * frac), "t": (x + w * frac, y + h), "b": (x + w * frac, y)}[side]


def arrow(a, b, ls="-", lw=0.9, cs="arc3,rad=0", style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=8, lw=lw, ls=ls, color="black",
                                 connectionstyle=cs, shrinkA=0, shrinkB=0))


def poly_arrow(pts, ls="-", lw=0.9):
    for (x0, y0), (x1, y1) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x0, x1], [y0, y1], color="black", lw=lw, ls=ls, solid_capstyle="butt")
    arrow(pts[-2], pts[-1], ls=ls, lw=lw)


G1, G2, G3 = "#F2F2F2", "#E0E0E0", "#CFCFCF"
# ---- column 1: radio front end
box("link", 0.08, 1.95, 1.18, 0.78, "Tx/Rx at 5.23 GHz\n52 subcarriers\nchest reflection", G1, bold_title="OFDM link")
box("san", 0.08, 0.92, 1.18, 0.78, "$\\bar{Q}_k=H_kH_{k_0}^{*}/|H_{k_0}|$\n4-s static removal\n100$\\to$50 Hz", G1, bold_title="Sanitisation")
# ---- column 2: encoder
box("enc", 1.52, 0.92, 1.22, 1.81, "2 complex conv\nlayers (K=16, C=24)\nmodReLU\n\nreceptive field\n180 ms\n\n$\\varphi=[|z|,\\mathrm{Re}\\,z,\\mathrm{Im}\\,z]$", G2, bold_title="Complex encoder")
# ---- column 3: heads
box("onset", 3.00, 2.12, 1.30, 0.61, "pointwise, softplus\n$e(t)\\geq 0$", "#FFFFFF", bold_title="Onset head")
box("tcn", 3.00, 0.92, 1.30, 0.92, "dilations 1, 2, 4, 8\nfield 2.4 s\n$\\mathbf{h}(t)$", "#FFFFFF", bold_title="Context TCN")
# ---- column 4: lag and shape
box("lag", 4.56, 1.40, 1.12, 0.70, "$\\pi_t(\\ell)$, 41 lags\n$\\hat{\\tau}(t)$, $\\mathcal{H}_t$", G2, bold_title="Lag head")
box("shape", 4.56, 0.40, 1.12, 0.70, "$\\kappa_1,\\theta_1,a_2$\n$\\kappa_2,\\theta_2,\\delta_2$", G1, bold_title="Pulse kernel")
# ---- column 5: synthesis and output
box("syn", 5.94, 1.55, 1.18, 1.18, "foot-anchored pulses\nat latent lags\noverlap-add $\\hat{y}_0$\nrefiner $\\rho$, $\\mathcal{N}$", G3, bold_title="Beat-synchronous\nsynthesis")
box("out", 5.94, 0.40, 1.18, 0.82, "$\\hat{y}(t)$, $\\hat{\\tau}_b$, $\\mathcal{H}_t$\nno reference used", "#FFFFFF", bold_title="Outputs")
# ---- training-only loss
box("loss", 3.00, 0.08, 1.30, 0.56, "soft-DTW divergence\n+ lag priors", "#FFFFFF", ls="--", bold_title="Loss (training)")

# forward arrows
arrow(anchor("link", "b"), anchor("san", "t"))
arrow(anchor("san", "r"), (1.52, 0.92 + 0.39))
arrow((2.74, 2.425), anchor("onset", "l"))
arrow((2.74, 1.38), anchor("tcn", "l"))
arrow(anchor("tcn", "r", 0.75), anchor("lag", "l", 0.4))
poly_arrow([anchor("tcn", "r", 0.25), (4.43, 0.92 + 0.92 * 0.25), (4.43, 0.75), anchor("shape", "l")])
poly_arrow([anchor("onset", "r"), (5.80, 2.425), (5.80, 2.42), (5.94, 2.42)])
arrow(anchor("lag", "r"), (5.94, 1.75))
poly_arrow([anchor("shape", "r", 0.75), (5.82, 0.40 + 0.70 * 0.75), (5.82, 1.62), (5.94, 1.62)])
arrow(anchor("syn", "b"), anchor("out", "t"))
# reference into loss, output into loss (training only)
ax.text(1.52 + 0.61, 0.36, "reference $y(t)$\n(training only)", ha="center", va="center", fontsize=FS - 0.4)
arrow((2.53, 0.36), anchor("loss", "l", 0.5), ls="--")
poly_arrow([anchor("out", "b", 0.25), (5.94 + 1.18 * 0.25, 0.20), (4.30, 0.20)], ls="--")
# dashed reverse-mode gradient path: loss -> encoder (reaches every learnable block)
poly_arrow([anchor("loss", "t", 0.2), (3.26, 0.80), (2.13, 0.80), anchor("enc", "b", 0.5)], ls=(0, (3, 2)), lw=0.9)
ax.text(2.62, 0.765, "$\\nabla_{\\Theta}\\mathcal{L}$ (reverse mode)", ha="center", va="top", fontsize=FS - 0.4)

# geometry check: no overlaps, minimum clearance
gap = 0.08
for (a, A), (b, Bx) in itertools.combinations(boxes.items(), 2):
    ax0, ay0, aw, ah = A; bx0, by0, bw, bh = Bx
    sep_x = max(bx0 - (ax0 + aw), ax0 - (bx0 + bw))
    sep_y = max(by0 - (ay0 + ah), ay0 - (by0 + bh))
    if sep_x < gap and sep_y < gap:
        sys.exit(f"boxes too close: {a} {b} ({sep_x:.2f}, {sep_y:.2f})")
out = sys.argv[1] if len(sys.argv) > 1 else "fig_arch.png"
fig.savefig(out, dpi=400)
print("saved", out)
