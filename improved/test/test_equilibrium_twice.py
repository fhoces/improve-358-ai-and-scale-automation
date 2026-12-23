"""MADE UP, FOR EXECUTION ONLY. Second check of 23 December 2026: small invented economies solved a second way.
Here each firm picks the share of every task it automates by a numerical search for its highest profit against its demand curve (Equations 1 to 3,
23, A5 and A7 typed again), and a root finder looks for the wage, output and industry price levels (A4, A6, A9). Nothing of code/ is used for that
side: no cutoff formula, no incomplete gamma function. Prints passed or failed only.

Limit: every automatable task here is at most 8 percent of the work. When one such task is a tenth of the work or more, the paper's printed conditions
can hold at two points for one firm, one with little and one with much automation, and economy.py keeps the first even when the second pays more.
b4_run.py therefore solves the main years from both ends and says when they differ."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import numpy as np
from scipy.optimize import minimize, root
from scipy.integrate import cumulative_simpson
from scipy.interpolate import CubicSpline
from economy import Economy
lam, th, eta, rho = .5, 1.3, 4., .8                                  # Table 1, p. 29
bad = 0
def check(name, ok):
    global bad; bad += (not ok); print("passed" if ok else "FAILED", "-", name)
# varieties of a task: productivity Z t^(-1/theta), t exponential; the least productive share exp(-t) is automated
_x = np.linspace(0, 700**.2, 40001)
_S = CubicSpline(_x, cumulative_simpson(5*_x**4*(_x**5)**((1 - lam)/th)*np.exp(-_x**5), x=_x, initial=0))
left = lambda t: _S(np.clip(t, 0, 700)**.2)                          # integral of z^(lambda-1) over the varieties left to labor

def best(w, r, q, a, ci, Yi):
    mu, D = eta/(eta - 1), q["J"]**(eta/(1 - eta))*ci**eta*Yi
    def out(lt):
        t = np.exp(lt); sh = np.exp(-t)
        labor = np.sum(q["xi"]*left(t)*(w/q["z"])**(1 - lam)) + q["zl_pow"]*w**(1 - lam)
        v = np.sum(q["xi"]*sh*(r/q["zk"])**(1 - lam)) + labor
        c = v**(1/(1 - lam)); y = D*(c/a)**(-eta)
        return (mu - 1)*c/a*y - r*np.sum(sh/(q["zf"]*q["B"])), sh, c, labor/v*c*y/a/w
    n, b = len(q["xi"]), None
    f = lambda l: -np.log(max(out(l)[0], 1e-300))
    for s in [np.full(n, k) for k in (3., 0., -3., -8.)] + [np.where(np.arange(n) == i, -3., 3.) for i in range(n)]:
        o = minimize(f, s, method="L-BFGS-B", bounds=[(-30, 5)]*n, options=dict(ftol=1e-15, gtol=1e-11))
        o = minimize(f, o.x, method="Nelder-Mead", bounds=[(-30, 5)]*n, options=dict(xatol=1e-10, fatol=1e-16, maxiter=5000, maxfev=5000))
        if b is None or o.fun < b.fun - 1e-13:
            b = o
    return out(b.x)[1:]

def second(E, r):
    J = np.array([q["J"] for q in E.I], float); keep = []
    def gaps(v):
        w, Y, ci = np.exp(v[0]), np.exp(v[1]), np.exp(v[2:]); keep.clear(); new = []
        for q, k in zip(E.I, ci):
            z = [best(w, r, q, a, k, q["J"]**(rho/(eta - 1))*k**(-rho)*Y) for a in q["a"]]
            keep.extend((q["J"]*m, q["J"]*m*l, np.sum(sh*q["xi"])/q["xi"].sum()) for m, (sh, _, l) in zip(q["mass"], z))
            new.append(np.sum(q["mass"]*(np.array([c for _, c, _ in z])/q["a"])**(1 - eta))**(1/(1 - eta)))
        new = np.array(new); cbar = np.sum(J**((1 - rho)/(1 - eta))*new**(1 - rho))**(1/(1 - rho))
        return np.r_[np.log(sum(l for _, l, _ in keep)/E.L), np.log(cbar), np.log(new/ci)]
    s = root(gaps, np.r_[0, np.log(E.L), [np.log(q["ci0"]) for q in E.I]], method="hybr", options=dict(xtol=1e-10, eps=1e-5))
    ok = np.abs(gaps(s.x)).max() < 1e-7
    return ok, s.x, np.array(keep)

rng = np.random.default_rng(5); inside = 0
for k in range(6):
    ind = []
    for i in range(2):
        xi = rng.uniform(.01, .08, 2); xi = np.r_[xi, 1 - xi.sum()]
        ind.append(dict(name=str(i), J=int(rng.integers(20, 400)), xi=xi[:2], zk=np.exp(rng.normal(0, 1.5, 2)), zf=np.exp(rng.normal(-4, 1.5, 2)),
                        z=np.exp(rng.normal(0, .7, 2)), xi_l=xi[2], zl_pow=xi[2]*np.exp(rng.normal(0, .4)), B=np.exp(-1.)))
    for q, e in zip(ind, rng.dirichlet([3, 3])):
        q["emp_share"] = e
    E = Economy(ind, 1000., k=4); r = np.exp(rng.uniform(-3, -.5)); s = E.solve(r, np.exp(-1.), tol=1e-12)
    ok, v, f = second(E, r); check(f"economy {k + 1}: the second calculation finds an equilibrium", ok)
    part = np.concatenate([(x[2]*q["xi"]).sum(-1)/q["xi"].sum() for x, q in zip(s["keep"], E.I)]); inside += ((part > .02) & (part < .98)).sum()
    check(f"economy {k + 1}: same wage, output and industry price levels", np.allclose(np.r_[np.log(s["w"]), np.log(s["Y"]), np.log(s["ci"])], v, atol=2e-6, rtol=0))
    check(f"economy {k + 1}: same share of automated varieties in every firm", np.allclose(part, f[:, 2], atol=1e-6))
    a = E.adoption(s); u = f[:, 2] > .1
    check(f"economy {k + 1}: same adoption rates, by firms and by employment", np.allclose(a[:2], [f[u, 0].sum()/f[:, 0].sum(), f[u, 1].sum()/f[:, 1].sum()], atol=1e-6))
check("some firms are partly automated, so the test bites", inside >= 5)
print("ALL PASSED" if not bad else f"{bad} FAILED")
