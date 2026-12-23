"""Checks of the firm block that need no data: algebra of Lemma 1, printed elasticities against numerical derivatives."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
import numpy as np, scaling, firm
bad = 0
def check(name, got, want, tol):
    global bad
    g = np.max(np.abs(np.asarray(got) - np.asarray(want)))
    ok = g < tol; bad += (not ok)
    print(("passed" if ok else "FAILED"), name, f"largest gap {g:.1e}")
for e, x in ((.002, 2), (.05, 5), (.1, 60), (.2, 400)):
    check(f"Lemma 1 against numerical minimization, e={e}, x={x}", scaling.log_productivity(e, x), scaling.by_minimization(e, x), 1e-4)
# the parameters of Figure 1 made general: finite marginal and fixed productivity
lam, th = .5, 1.3
zk = np.exp([1., -2, -5, 0]); zf = np.exp([-4., -6, -9, 0]); zf[3] = 1; zk[3] = 0
xi = np.array([.05, .1, .05, .8]); zb = np.array([1., 2., .5, 1.])
def f(w, r, y): 
    s = firm.solve(w, r, zk, zf, zb, xi, np.array([y]), lam, th)
    return firm.outcomes(s, w, r, zk, zf, zb, xi, np.array([y]), lam, th), s
for lr in (-3., -6., -9., -14.):   # at log r = 0 this firm uses no machines and the ratios are undefined
    r, h = np.exp(lr), 1e-4
    o, s = f(1., r, 10.)
    d = lambda k, up, dn: (np.log(up[k]) - np.log(dn[k]))/(2*h)
    ru, rd = f(1., r*np.exp(h), 10.)[0], f(1., r*np.exp(-h), 10.)[0]
    yu, yd = f(1., r, 10*np.exp(h))[0], f(1., r, 10*np.exp(-h))[0]
    cu, cd = f(1., r*np.exp(h), 10.)[1], f(1., r*np.exp(-h), 10.)[1]
    check(f"Equation 17, cost to machine price, log r={lr}", o["Omega_K"], d("total", ru, rd), 1e-5)
    check(f"Equation 18, cost to output, log r={lr}", o["eps"], d("total", yu, yd), 1e-5)
    check(f"Equation 20, marginal cost to machine price, log r={lr}", o["Omega_mK"], d("c", cu, cd), 1e-5)
    check(f"Equation 21, substitution elasticity, log r={lr}", o["sigma"], d("labor", ru, rd)/o["Omega_K"], 1e-3)
    check(f"Equation 22, machine demand to output, log r={lr}", o["eta_K"], d("machines", yu, yd), 1e-4)
    check(f"Equation 22, labor demand to output, log r={lr}", o["eta_L"], d("labor", yu, yd), 1e-4)
    check(f"same fixed point from both starts, log r={lr}", s["c"], firm.solve(1., r, zk, zf, zb, xi, np.array([10.]), lam, th, start="machine")["c"], 1e-8)
# a firm on which plain iteration goes back and forth for ever (second check, 23 December 2026): the old code returned one of the two ends
a2 = (1., 5., np.array([200., .3]), np.array([5., .02]), np.array([1., 1.]), np.array([.9, .05]), np.array([1.]), lam, th, .05, 1.)
for start in ("labor", "machine"):
    s = firm.solve(*a2, start=start)
    check(f"the marginal cost solves Equation 14 where plain iteration fails, start {start}", s["gap"], 0, 1e-9)
print("ALL PASSED" if not bad else f"{bad} FAILED")
