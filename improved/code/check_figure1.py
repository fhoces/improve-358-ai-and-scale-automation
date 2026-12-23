"""Draws the six panels of Figure 1 (p. 18) from the parameters printed in its note and compares them with the curves read
off the authors' image. Panel B needs the firm's scale y/a, which the note does not give: 1 is used (out/choices.tsv).
Needs inputs/fig18_0.png to fig18_5.png, the images inside the PDF, in order (see inputs/SOURCES.tsv)."""
import os, numpy as np
from PIL import Image
import firm
from params import LAMBDA as lam, THETA as th
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
INF = np.inf
from scipy.special import gamma
xi = np.array([.01]*4 + [.96])
# The note sets average labor productivity (Z with two bars) to 1. "scale" sets the Frechet scale Z_tau to 1 instead.
READINGS = {"note: average labor productivity = 1": np.ones(5),
            "scale: Frechet scale Z = 1": np.ones(5)*gamma(1 + (1 - lam)/th)**(-1/(1 - lam))}
A = dict(zk=np.array([1, np.exp(-10), np.exp(-20), np.exp(-30), 0]), zf=np.array([INF]*4 + [1.]))
B = dict(zk=np.array([INF]*4 + [0.]), zf=np.array([1, np.exp(-10), np.exp(-20), np.exp(-30), 1.]))
# tick positions in pixels: (pixel, value) twice per axis
XA, XB = ((325, 10), (2262, -40)), ((426, -5), (2260, -40))
Y = {"share": ((284, .04), (1982, .005)), "sigma": ((262, 25), (2149, 0)), "cost": ((186, .012), (2224, 0))}
val = lambda p, t: t[0][1] + (p - t[0][0])*(t[1][1] - t[0][1])/(t[1][0] - t[0][0])


def model(P, lr, zb):
    o = dict(share=[], sigma=[], cost=[])
    for l in lr:
        s = firm.solve(1., np.exp(l), P["zk"], P["zf"], zb, xi, np.array([1.]), lam, th)
        q = firm.outcomes(s, 1., np.exp(l), P["zk"], P["zf"], zb, xi, np.array([1.]), lam, th)
        o["share"].append(q["automated"][0]); o["sigma"].append(q["sigma"][0]); o["cost"].append(q["Omega_K"][0])
    return {k: np.array(v) for k, v in o.items()}


def curve(path, kind):
    """The top edge of the curve or area, one value per pixel column (the line is about 12 pixels thick)."""
    a = np.asarray(Image.open(path).convert("RGB")).astype(int)[190:2222, 330:2255]
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    m = (b > 200) & (r < 60) & (g < 60) if kind == "share" else (a.max(2) < 25) if kind == "sigma" else (r > 170) & (b < 60) & (g < 150)
    xs, ys = [], []
    for j in range(m.shape[1]):
        i = np.where(m[:, j])[0]
        if 4 < len(i) and i[-1] - i[0] < 22:          # flat enough to read one value
            xs.append(j + 330); ys.append((i[0] + i[-1])/2 + 190)
    return np.array(xs), np.array(ys)


def peaks(path, X):
    """Highest point of the cost-share curve in each quarter of the panel, read off the image."""
    a = np.asarray(Image.open(path).convert("RGB")).astype(int)[190:2222, 330:2255]
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    m = (r > 170) & (b < 60) & (g < 150)
    out = []
    for q in range(4):
        lo = q*m.shape[1]//4; s = m[:, lo:(q + 1)*m.shape[1]//4]
        i = np.where(s.any(1))[0][0]
        out.append((val(np.where(s[i])[0].mean() + lo + 330, X), val(i + 196, Y["cost"])))
    return out


lines = []
for name, P, X, first in (("A, no fixed costs", A, XA, 0), ("B, no marginal costs", B, XB, 3)):
    fine = np.arange(10 if first == 0 else -3.05, -40.01, -.01)
    for reading, zb in READINGS.items():
        m = model(P, fine, zb)
        lines.append(f"\nFigure 1 panel {name}. Reading: {reading}")
        for n, kind in enumerate(("share", "sigma", "cost")):
            px, py = curve(os.path.join(HERE, "inputs", f"fig18_{first + n}.png"), kind)
            lr, drawn = val(px, X), val(py, Y[kind])
            gap = np.abs(np.interp(-lr, -fine, m[kind]) - drawn)
            gap = gap[np.isfinite(gap)]
            top = {"share": .04, "sigma": 25, "cost": np.nanmax(m[kind])}[kind]
            lines.append(f"  {kind}: {len(gap)} points; gap in percent of {top:.4g}: median {np.median(gap)/top:.2%}, 95th percentile {np.quantile(gap, .95)/top:.2%}, largest {gap.max()/top:.2%}")
        d = peaks(os.path.join(HERE, "inputs", f"fig18_{first + 2}.png"), X)
        ranges = ((9, -5), (-6, -15), (-16, -25), (-26, -35)) if first == 0 else ((-3.05, -10), (-12, -20), (-22, -30), (-32, -40))
        for (lo, hi), (dx, dy) in zip(ranges, d):
            k = (fine <= lo) & (fine >= hi); j = m["cost"][k].argmax()
            lines.append(f"  peak of the cost share: ours {m['cost'][k][j]:.5f} at log price {fine[k][j]:.2f}; drawn {dy:.5f} at {dx:.2f}")
print("\n".join(lines))
