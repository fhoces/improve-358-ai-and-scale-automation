"""Business Dynamics Statistics 2022, 4-digit industries by firm size.
(1) The Pareto shape of firm productivity from Equation 40 (Table 1 prints 3.7). (2) The number of firms per industry.
Input: inputs/bds2022_vcn4_fz.csv. Output: out/pareto.txt, out/firms_by_industry.csv."""
import os, numpy as np, pandas as pd
from params import ETA, PARETO
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LOWER = dict(a=1, b=5, c=10, d=20, e=100, f=500, g=1000, h=2500, i=5000, j=10000)     # lower bound of each size bin


def shape(b, complete_only=False, first_bin=True):
    """OLS of log(employment share above l) on log l with industry effects. Suppressed cells (D) count as 0 employees."""
    rows = []
    for i, g in b.groupby("vcnaics4"):
        g = g.sort_values("l")
        if complete_only and g.e.isna().any():
            continue
        e = g.e.fillna(0).to_numpy()
        if e.sum() <= 0:
            continue
        above = e[::-1].cumsum()[::-1]/e.sum()
        rows += [(i, np.log(l), np.log(s)) for l, s in zip(g.l, above) if s > 0 and (first_bin or l > 1)]
    d = pd.DataFrame(rows, columns=["i", "x", "y"])
    dm = d[["x", "y"]] - d.groupby("i")[["x", "y"]].transform("mean")
    slope = (dm.x*dm.y).sum()/(dm.x**2).sum()
    return (1 - slope)*(ETA - 1), d.i.nunique(), len(d)


if __name__ == "__main__":
    b = pd.read_csv(os.path.join(HERE, "inputs", "bds2022_vcn4_fz.csv"), dtype={"vcnaics4": str})
    b = b[b.year == 2022].copy()
    b["l"] = b.fsize.str[0].map(LOWER); b["e"] = pd.to_numeric(b.emp, errors="coerce")
    b["n"] = pd.to_numeric(b.firms, errors="coerce")
    o = []
    for name, k in (("Equation 40 as written, suppressed cells as zero (used)", {}), ("only industries with no suppressed cell", dict(complete_only=True)),
                    ("without the first bin, where the share is always 1", dict(first_bin=False)), ("both", dict(complete_only=True, first_bin=False))):
        t, n, m = shape(b, **k)
        o.append(f"{name}: {t:.3f} ({n} industries, {m} points); printed {PARETO}")
    open(os.path.join(HERE, "out", "pareto.txt"), "w").write("\n".join(o) + "\n"); print("\n".join(o))
    f = b.groupby("vcnaics4").agg(firms=("n", "sum"), employment=("e", "sum"), suppressed_bins=("e", lambda s: int(s.isna().sum())),
                                  suppressed_firm_counts=("n", lambda s: int(s.isna().sum())))      # those bins count as no firm in the sum
    f.to_csv(os.path.join(HERE, "out", "firms_by_industry.csv"))
