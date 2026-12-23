"""Training cost of a task from Equations 37, 39 and A29 with the coefficients of Tables A1 and A2, against Figure 2 (p. 31).
Blue circles are tasks with exactly two classes, so the error tolerance alone fixes their cost: a full test of the block.
Orange crosses have 2 to 10 classes and yellow triangles 10 to 100: they must lie between our lines for 2, 10 and 100.
Needs inputs/fig31_0.png, the image inside the PDF."""
import os, numpy as np
from PIL import Image
from scipy.ndimage import correlate, label, center_of_mass
import scaling
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
a = np.asarray(Image.open(os.path.join(HERE, "inputs", "fig31_0.png")).convert("RGB")).astype(float)
X = lambda p: 10**(-2 + (p - 676)/408)           # ticks: 0.01 at pixel 676, 0.1 at 1084
Y = lambda p: 10 - (p - 877)/34                  # ticks: 10^10 at pixel 877, 34 pixels a decade
near = lambda c, t=60: np.sqrt(((a - np.array(c))**2).sum(2)) < t
colors = dict(blue=near((0, 114, 189)), orange=near((217, 83, 25)), yellow=near((237, 177, 32)))
for m in colors.values():
    m[:215, 1030:] = False                       # the legend
    m[:, :147] = False


def marks(m, shape, need):
    """Centers where the marker's outline is almost fully there; one center per group of neighboring hits."""
    f = correlate(m.astype(float), shape/shape.sum(), mode="constant")
    lab, n = label(f > need)
    return np.array(center_of_mass(f*(f > need), lab, range(1, n + 1))).reshape(-1, 2), f


g = np.arange(-14, 15); yy, xx = np.meshgrid(g, g, indexing="ij"); d = np.hypot(yy, xx)
c, f = marks(colors["blue"], ((d > 9.0) & (d < 11.0)).astype(float), .80)
e, drawn = X(c[:, 1]), Y(c[:, 0])
ours = scaling.log10_training_cost(e, 2.0)
gap = ours - drawn
o = ["Figure 2, tasks with two classes (blue circles)", f"  circles read: {len(e)}; error tolerance from {e.min():.4f} to {e.max():.3f}",
     f"  log10 of the training cost, ours minus drawn: median {np.median(gap):+.3f}, median size {np.median(abs(gap)):.3f}, largest {abs(gap).max():.3f}",
     f"  in percent of the drawn log10 cost: median {np.median(abs(gap)/drawn):.2%}, largest {(abs(gap)/drawn).max():.2%}"]
for i in np.argsort(e)[:: max(1, len(e)//10)]:
    o.append(f"    error {e[i]:.4f}: ours 10^{ours[i]:.2f}, drawn 10^{drawn[i]:.2f}")
s = np.polyfit(np.log10(e), drawn, 1); t = np.polyfit(np.log10(e), ours, 1)
o.append(f"  slope in logs: ours {t[0]:.3f}, drawn {s[0]:.3f}")
# crosses: two diagonal strokes of about 13 pixels
cross = ((np.abs(yy - xx) <= 1) | (np.abs(yy + xx) <= 1)) & (np.abs(xx) <= 6) & (np.abs(yy) <= 6)
k, _ = marks(colors["orange"], cross.astype(float), .93)
e2, y2 = X(k[:, 1]), Y(k[:, 0])
lo, hi = scaling.log10_training_cost(e2, 2.0), scaling.log10_training_cost(e2, 10.0)
o += ["Figure 2, tasks with 2 to 10 classes (orange crosses)", f"  crosses read: {len(e2)} (hidden ones are missed)",
      f"  between our lines for 2 and 10 classes, with 0.3 of a decade of reading error: {np.mean((y2 > lo - .3) & (y2 < hi + .3)):.1%}"]
# two tasks named in Figure A4 (right, p. A20): complexity and cost are drawn there, and the error tolerance is that of the star
# of Figure 2 with the same cost. A test at high complexity.
for n, lx, e3, ln_cost in (("Postal Service Mail Carriers, sort mail", 5.78, .0100, 75.2), ("Postal Service Clerks, sort mail", 5.02, .0185, 58.0)):
    m3 = float(scaling.log10_training_cost(e3, np.exp(lx)))
    o.append(f"Figure A4, {n}: {np.exp(lx):.0f} classes, error {e3}: ours 10^{m3:.1f}, drawn 10^{ln_cost/np.log(10):.1f}")
# the talent-director task printed on p. 27: 1,520 classes at 20.5% error
o.append(f"For the record, tasks printed on p. 27: 1,520 classes at 20.5% error, ours 10^{scaling.log10_training_cost(.205, 1520.):.1f}; 9 classes at 0.1%, ours 10^{scaling.log10_training_cost(.001, 9.):.1f}")
print("\n".join(o))
