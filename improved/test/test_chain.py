"""MADE UP, FOR EXECUTION ONLY. Runs the whole chain on invented answers for real O*NET tasks in 12 real industries, with a planted
compute price and fixed-cost shifter. Prints passed or failed, never a result."""
import csv, json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import numpy as np, pandas as pd
import b3_questions as q, b4_run, firm, economy
from params import LAMBDA as lam, THETA as th, ETA as eta, RHO as rho, ANNUAL_DECLINE
bad = 0
def check(name, ok):
    global bad; bad += (not ok); print("passed" if ok else "FAILED", "-", name)
rng = np.random.default_rng(358); tmp = tempfile.mkdtemp()
T = q.tasks(); planted = {t["task_id"] for i, t in enumerate(T) if rng.random() < .035}
def write(stage, path, value):
    with open(path, "w") as f:
        for t in T:
            if stage == "type" or (t["task_id"] in planted) == (stage == "vision"):
                names = ["w"] if stage == "type" else list(q.VISION if stage == "vision" else q.OTHER)
                base = {n: value(t, n) for n in names}
                for n in names:
                    for k in range(q.DRAWS):
                        c = json.dumps({"computer vision": base[n], "other": round(1 - base[n], 3)}) if stage == "type" else str(base[n])
                        f.write(json.dumps(dict(custom_id=f"{stage}|{t['task_id']}|{n}|{k}", response=dict(body=dict(choices=[dict(message=dict(content=c))])))) + "\n")
draw = dict(freq=lambda: round(float(np.exp(rng.normal(3, 1.5))), 2), time=lambda: round(float(rng.beta(1, 9)) + .001, 4),
            error=lambda: round(float(np.exp(rng.normal(-3, .7)).clip(.001, .3)), 4), classes=lambda: round(float(2 + np.exp(rng.normal(1.2, .8))), 1))
write("type", f"{tmp}/type.jsonl", lambda t, n: .7 if t["task_id"] in planted else .1)
for s in ("vision", "other"):
    write(s, f"{tmp}/{s}.jsonl", lambda t, n: draw[n]())
q.read("type", f"{tmp}/type.jsonl", f"{tmp}/vision.csv"); q.read("vision", f"{tmp}/vision.jsonl", f"{tmp}/vision_measures.csv"); q.read("other", f"{tmp}/other.jsonl", f"{tmp}/other_measures.csv")
v = pd.read_csv(f"{tmp}/vision.csv"); check("the ten-of-ten rule returns the planted vision tasks", set(v.task_id[v.vision == 1].astype(str)) == planted)
t = b4_run.measures(tmp)
only = ["236100", "311800", "445100", "457100", "522100", "541500", "561700", "621100", "622100", "722500", "484000", "4450A1"]
e = b4_run.build(t, only=only, k=40)
check("industry weights add to one", all(abs(i["xi"].sum() + i["xi_l"] - 1) < 1e-9 for i in e.I))
# no automation: employment shares and wage are the data
s0 = e.solve(np.exp(60.)); check("with compute too dear, nothing is automated and w = 1", abs(s0["w"] - 1) < 1e-8 and e.adoption(s0)[2] < 1e-12)
check("and industries have the observed employment shares", np.allclose(s0["Psi"], [i["emp_share"] for i in e.I], atol=1e-8))
# plant a price and shifter where some firms adopt
B0 = -6.0
lr = next(l for l in np.arange(40, -60, -.5) if e.adoption(e.solve(np.exp(l), np.exp(B0), tol=1e-7))[1] > .024)
s = e.solve(np.exp(lr), np.exp(B0), tol=1e-11); a = e.adoption(s)
check("the equilibrium converges", s["gap"] < 1e-10); check("price index equals the numeraire", abs(s["cbar"] - 1) < 1e-9)
# independent accounts, with the firm module
bill = fixed = var = 0
for n, (i, P) in enumerate(zip(e.I, s["Psi"])):
    sh = s["keep"][n][0]; y = P*sh/i["J"]*s["Y"]/s["c"][n]           # y/a from the firm's variable cost
    o = firm.solve(s["w"], s["r"], i["zk"], i["zf"]*s["B"], i["zbar"], i["xi"], y, lam, th, i["xi_l"], i["zl_bar"])
    check(f"industry {i['name']}: the firm module gives the same marginal costs", np.allclose(o["c"], s["c"][n], rtol=1e-7))
    z = firm.outcomes(o, s["w"], s["r"], i["zk"], i["zf"]*s["B"], i["zbar"], i["xi"], y, lam, th, i["xi_l"], i["zl_bar"])
    bill += s["w"]*np.sum(i["J"]*i["mass"]*z["labor"]); var += np.sum(i["J"]*i["mass"]*s["c"][n]*y)
check("labor demand equals labor supply", abs(bill/(s["w"]*e.L) - 1) < 1e-6); check("variable costs add to cbar Y (A9)", abs(var/s["Y"] - 1) < 1e-6)
wrm = e.solve(np.exp(lr), np.exp(B0), tol=1e-11, warm=e.solve(np.exp(lr - 3), np.exp(B0)))
check("the same equilibrium from a start with more automation", abs(np.log(wrm["w"]/s["w"])) < 1e-8 and np.allclose(e.adoption(wrm), a, atol=1e-8))
r, B, got = e.calibrate(a[0], a[1], lr=(lr - 15, lr + 15), lb=(B0 - 10, B0 + 10), steps=22)
check("the calibration gives back the planted adoption rates", abs(got[0] - a[0]) < 3e-4 and abs(got[1] - a[1]) < 3e-3)
class Steps(economy.Economy):          # rates that jump over the target: the closest pair must come back, not the last one tried (second check)
    def __init__(self, edge): self.edge = edge
    def solve(self, r, B, tol=0): return np.log(r), np.log(B)
    def adoption(self, s): return (.006 if s[1] > self.edge else .0005), .024*np.exp(-s[0]), 0
check("a target that lies inside a jump: the closest rates are returned", all(Steps(x).calibrate(.005, .024, steps=12)[2][0] == .006 for x in (.1, .7, 1.3, 2.9, 5.)))
p = pd.DataFrame(e.path(lr, B0, ANNUAL_DECLINE, years=range(2023, 2036)), columns=["y", "f", "l", "v", "w", "Y", "gap"])
check("adoption never falls as compute gets cheaper", (p.f.diff().dropna() >= -1e-9).all() and (p.l.diff().dropna() >= -1e-9).all())
check("wage and output rise along the path, and every year converged", (p.w.diff().dropna() > 0).all() and (p.Y.diff().dropna() > 0).all() and p.gap.max() < 1e-8)
print("ALL PASSED" if not bad else f"{bad} FAILED")
