"""One firm (or many, by broadcasting): which task varieties it automates, given prices and its scale.
Equations 14 to 27, A1 to A3. Tasks are on the last axis.

zk, zf : marginal and fixed productivity of compute (inf allowed, 0 = cannot be automated)
zbar   : average labor productivity of the task (the paper's Z with two bars)
xi     : task weight;  scale : y/a, output over productivity
"""
import numpy as np
from scipy.special import gammainc, gamma, gammaln


def cutoff(c, w, r, zk, zf, zbar, xi, scale, lam, th):
    """Relative cutoff z-hat (Equation 24), as x = z-hat^(-theta), and the scale advantage SA."""
    s = 1 + (1 - lam)/th
    z = zbar*gamma(s)**(1/(1 - lam))                    # from Zbar^(lam-1) = Z^(lam-1) Gamma(1+(1-lam)/theta)
    c = np.asarray(c)[..., None]
    scale = np.asarray(scale)[..., None]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # (z_K / z_f) / y_K, with y_K = xi (r / (z_K c))^(-lam) scale
        ratio = np.where(np.isinf(zf), 0.0, np.exp((1 - lam)*np.log(np.where(np.isinf(zk), 1.0, zk))
                         - np.log(zf) + lam*np.log(r/c) - np.log(xi*scale)))
        fin = np.isfinite(zk)
        sa = (1 + (1 - lam)*ratio)**(-1/(1 - lam))
        lz = np.where(fin, np.log(w/r) + np.log(np.where(fin, zk, 1.0)) - np.log(z) + np.log(sa), 0.0)
        # limit z_K -> infinity: z* = (w/r) [ (1-lam) / (z_f y_K/z_K^lam) ]^(-1/(1-lam)), the term z_K cancels
        lim = np.log((1 - lam)) - np.log(zf) + lam*np.log(r/c) - np.log(xi*scale)
        lz = np.where(fin, lz, np.log(w/r) - np.log(z) - lim/(1 - lam))
        sa = np.where(fin, sa, 0.0)
        x = np.exp(np.clip(-th*lz, -700, 700))
    x = np.where((zk == 0) | (xi == 0), np.inf, x)
    return x, sa


def shares(x, lam, th):
    """phi_K and phi_L (Equation 25)."""
    s = 1 + (1 - lam)/th
    return np.exp(-x), np.where(np.isinf(x), 1.0, gammainc(s, np.where(np.isinf(x), 1.0, x)))


def solve(w, r, zk, zf, zbar, xi, scale, lam, th, xi_l=0.0, zbar_l=1.0, start="labor", tol=1e-13, itmax=2000):
    """Fixed point in the marginal cost c (Equation 14). xi_l and zbar_l: one block of tasks that only labor does.
    start = "labor" begins where nothing is automated, "machine" where everything that can be is."""
    kr = np.where(np.isinf(zk) | (zk == 0), 0.0, (r/np.where(zk == 0, 1.0, zk))**(1 - lam))
    kl = (w/zbar)**(1 - lam)
    lab = xi_l*(w/zbar_l)**(1 - lam)
    scale = np.asarray(scale, float)
    c = (np.sum(xi*kl, -1) + lab)**(1/(1 - lam))*np.ones(scale.shape)
    if start == "machine":
        c = np.maximum((np.sum(xi*np.minimum(kl, np.where(zk == 0, kl, kr)), -1) + lab)**(1/(1 - lam)), 1e-300)*np.ones(scale.shape)
    for it in range(itmax):
        x, sa = cutoff(c, w, r, zk, zf, zbar, xi, scale, lam, th)
        pk, pl = shares(x, lam, th)
        new = (np.sum(xi*(pk*kr + pl*kl), -1) + lab)**(1/(1 - lam))
        gap = np.max(np.abs(np.log(new/c)))
        c = new
        if gap < tol:
            break
    if gap >= tol:          # the iteration can go back and forth; new(c) falls with c, so the solution is unique: bisection on log c
        hi = np.log((np.sum(xi*kl, -1) + lab)**(1/(1 - lam))*np.ones(scale.shape)); lo = hi - 80
        for it in range(it, it + 100):
            mid = (lo + hi)/2
            pk, pl = shares(cutoff(np.exp(mid), w, r, zk, zf, zbar, xi, scale, lam, th)[0], lam, th)
            above = np.log(np.sum(xi*(pk*kr + pl*kl), -1) + lab)/(1 - lam) > mid
            lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
        c = np.exp((lo + hi)/2); x, sa = cutoff(c, w, r, zk, zf, zbar, xi, scale, lam, th); pk, pl = shares(x, lam, th)
        gap = np.max(np.abs(np.log(np.sum(xi*(pk*kr + pl*kl), -1) + lab)/(1 - lam) - np.log(c)))
    return dict(c=c, x=x, sa=sa, pk=pk, pl=pl, iterations=it + 1, gap=gap)


def outcomes(sol, w, r, zk, zf, zbar, xi, scale, lam, th, xi_l=0.0, zbar_l=1.0):
    """Cost shares and elasticities (Equations 16 to 22, A1 to A3) at a solution."""
    c, x, sa, pk, pl = (sol[k] for k in ("c", "x", "sa", "pk", "pl"))
    scale = np.asarray(scale, float)
    vc = c*scale
    wkt = xi*pk*np.where(np.isinf(zk) | (zk == 0), 0.0, (r/np.where(zk == 0, 1.0, zk)))**(1 - lam)/c[..., None]**(1 - lam)
    wlt = xi*pl*(w/zbar)**(1 - lam)/c[..., None]**(1 - lam)
    ol_lab = xi_l*(w/zbar_l)**(1 - lam)/c**(1 - lam)
    fx = np.where(pk > 0, r*pk/np.where(zf == 0, np.inf, zf), 0.0)      # fixed cost per task
    ok, ol, cf = wkt.sum(-1), wlt.sum(-1) + ol_lab, fx.sum(-1)
    of = cf/vc
    zeta = 1 - sa**(1 - lam)
    xf = np.where(np.isinf(x), 0.0, x)
    s = 1 + (1 - lam)/th
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        lg = s*np.log(xf) - xf - np.log(np.maximum(gammainc(s, xf), 1e-300)) - gammaln(s)
        g1 = np.where((xf > 0) & (pl > 0), th*np.exp(lg), 0.0)          # elasticity of the selection function (26)
        g1 = np.where(xf > 500, 0.0, g1)
        g1 = np.where((xf > 0) & (xf < 1e-250), th*s, g1)
        ef_zg = np.where(cf > 0, (fx*zeta*th*xf).sum(-1)/np.where(cf > 0, cf, 1), 0.0)
        ef_g = np.where(cf > 0, (fx*th*xf).sum(-1)/np.where(cf > 0, cf, 1), 0.0)
        a = lam/(1 - lam)*of*ef_zg
        theta = a/(1 + a)
        omk = theta + (1 - theta)*(ok + of*ef_g)
        bigk = (ok + of)/(1 + of)
        el_g = (wlt*g1).sum(-1)/ol
        el_zg = (wlt*zeta*g1).sum(-1)/ol
        sigma = lam + el_g/bigk + (omk - bigk)/bigk*lam + (1 - omk)/bigk*lam/(1 - lam)*el_zg
    eps = 1/(1 + of)
    return dict(automated=(xi*pk).sum(-1), omega_k=ok, omega_l=ol, omega_f=of, Omega_K=bigk, Omega_L=ol/(1 + of),
                eps=eps, eps_m=-theta/lam, Omega_mK=omk, sigma=sigma, eta_K=eps*omk/bigk, eta_L=eps*(1 - omk)/(ol/(1 + of)),
                fixed=cf, labor=ol*vc/w, machines=(ok*vc + cf)/r, total=vc + cf)
