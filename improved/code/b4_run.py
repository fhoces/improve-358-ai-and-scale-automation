"""The whole chain once the answers of the language model exist: task measures, industry weights, calibration, Figure 5.
  python3 b4_run.py [folder with the answers] [folder for the results]
Needs in the first folder (default inputs/answers/): vision.csv (task_id, vision), vision_measures.csv (task_id, freq, time, error,
classes) and other_measures.csv (task_id, freq, time), as written by b3_questions.py read. THESE FILES DO NOT EXIST: the authors did not
publish their answers and none was bought. Without them the script stops."""
import os, sys, numpy as np, pandas as pd
import scaling
from economy import Economy
from params import (LAMBDA as lam, THETA as th, ANNUAL_DECLINE, TARGET_UNWEIGHTED, TARGET_WEIGHTED, PRINTED, LOG_R, LOG_B)
from scipy.special import gamma
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def measures(ans):
    """One line per task: vision or not, frequency, labor productivity Z = Freq / (TimeUse x wage), log z_K and log z_K^f."""
    t = pd.read_csv(os.path.join(HERE, "out", "tasks.csv"))
    v = pd.read_csv(os.path.join(ans, "vision.csv")); a = pd.read_csv(os.path.join(ans, "vision_measures.csv")); b = pd.read_csv(os.path.join(ans, "other_measures.csv"))
    vis = set(v.task_id[v.vision == 1])
    t = t.merge(pd.concat([a[a.task_id.isin(vis)], b[~b.task_id.isin(vis)]]), on="task_id", how="left")
    t["vision"] = t.task_id.isin(vis)
    n = len(t)
    t = t[(t.freq > 0) & (t.time > 0) & t.wage.notna()].copy()
    print(f"tasks left out, no usable frequency, time use or wage: {n - len(t)} of {n}")
    t["Z"] = t.freq/(t.time*t.wage)
    k = t.vision
    t.loc[k, "lzk"], t.loc[k, "lzf"] = scaling.log_productivity(t.error[k].clip(1e-6, .999), t.classes[k].clip(lower=2))
    t["xi_o"] = t.freq/t.groupby("onet").freq.transform("sum")           # frequency share of the task in its occupation (B.4)
    return t


def build(t, only=None, k=50):
    """Industries with weights xi = wage-bill share of the occupation times frequency share of the task (Appendix B.4)."""
    ind = pd.read_csv(os.path.join(HERE, "out", "industries.csv"), dtype={"NAICS": str})
    bill = pd.read_csv(os.path.join(HERE, "out", "wagebill.csv"), dtype={"NAICS": str})
    if only is not None:
        ind = ind[ind.NAICS.isin(only)]
    ind["emp_share"] = ind.emp/ind.emp.sum()
    zu = gamma(1 + (1 - lam)/th)
    t = t.assign(zpow=t.Z**(lam - 1)*zu)                                  # Zbar^(lam-1)
    v = t[t.vision]; o = t[~t.vision].assign(z1=lambda d: d.xi_o*d.zpow).groupby("onet").agg(x=("xi_o", "sum"), z=("z1", "sum"))
    out = []
    for r in ind.itertuples():
        b = bill[bill.NAICS == r.NAICS].set_index("onet").share
        b = b[b.index.isin(t.onet)]; b = b/b.sum()
        q = v[v.onet.isin(b.index)]; xi = q.xi_o.to_numpy()*b[q.onet].to_numpy()
        oo = o.reindex(b.index).fillna(0)
        out.append(dict(name=r.NAICS, J=float(r.firms), emp_share=r.emp_share, xi=xi, zk=np.exp(q.lzk.to_numpy()), zf=np.exp(q.lzf.to_numpy()),
                        z=q.Z.to_numpy(), xi_l=float((b*oo.x).sum()), zl_pow=float((b*oo.z).sum())))
    return Economy(out, labor=float((ind.emp*ind.wage).sum()), k=k)


def main(ans, res):
    need = ["vision.csv", "vision_measures.csv", "other_measures.csv"]
    miss = [f for f in need if not os.path.exists(os.path.join(ans, f))]
    if miss:
        sys.exit(f"STOP: the answers of the language model are missing ({', '.join(miss)} in {ans}). They were never published. See README.md.")
    e = build(measures(ans))
    r, B, a = e.calibrate(TARGET_UNWEIGHTED, TARGET_WEIGHTED, log=print)
    print(f"2023 after the calibration: firms {a[0]:.2%} (target {TARGET_UNWEIGHTED:.2%}), employment {a[1]:.2%} (target {TARGET_WEIGHTED:.2%})")
    if abs(a[0]/TARGET_UNWEIGHTED - 1) > .2 or abs(a[1]/TARGET_WEIGHTED - 1) > .2:
        print("WARNING: the calibration misses a target by more than a fifth")
    p = pd.DataFrame(e.path(r, B, ANNUAL_DECLINE), columns=["year", "firms", "employment", "varieties", "wage", "output", "gap"])
    os.makedirs(res, exist_ok=True); p.to_csv(os.path.join(res, "figure5.csv"), index=False)
    print(f"calibrated log r {r:.2f} (printed {LOG_R}, other units), log B {B:.2f} (printed {LOG_B})")
    print("every year of the path converged" if p.gap.max() < 1e-6 else "WARNING: a year of the path did not converge, see the column gap")
    for y in (2023, 2035):          # a firm with one heavy task can satisfy the printed conditions at two points (choices.tsv, start of the fixed point)
        x = np.exp(r + np.log(1 - ANNUAL_DECLINE)*(y - 2023)); b = np.exp(B)
        lo, hi = e.adoption(e.solve(x, b)), e.adoption(e.solve(x, b, warm=e.solve(x*np.exp(-8), b)))
        print(f"{y}: {'the same' if np.allclose(lo, hi, atol=1e-5) else 'WARNING: another'} equilibrium from a start with much automation")
    for y in (2023, 2025, 2035):
        g = p[p.year == y].iloc[0]
        for n, m in (("firms", "unweighted"), ("employment", "weighted")):
            print(f"{y} {n}: {g[n]:.1%}, printed {PRINTED[m][y]:.1%}, {'within' if abs(g[n]/PRINTED[m][y] - 1) <= .04 else 'not within'} 4 percent")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else os.path.join(HERE, "inputs", "answers"), a[1] if len(a) > 1 else os.path.join(HERE, "out"))
