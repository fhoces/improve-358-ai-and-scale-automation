"""The equilibrium (Appendix A.2, Equations A4 to A9), the calibration of Section 4.1 and the path of Section 4.3.

An economy is a list of industries; each holds its vision tasks (xi, zk, zf, zbar), one block of all other tasks (xi_l, zbar_l),
its number of firms J and its share of employment. Firms: a grid over the Pareto distribution of productivity."""
import numpy as np
from scipy.special import gamma
import firm
from params import LAMBDA as lam, ETA as eta, RHO as rho, THETA as th, PARETO, ADOPTION_CUTOFF


def firm_grid(J, k=50):
    """Shares of firms and productivity over the industry's lowest one. Bins are equal in the log of the rank, down to one firm."""
    u = np.exp(np.linspace(0, -np.log(max(J, 2)), k + 1)); u = np.append(u, 0.0)
    mass = u[:-1] - u[1:]
    mid = np.sqrt(np.maximum(u[:-1]*u[1:], 0)); mid[-1] = u[-2]/2
    return mass, mid**(-1/PARETO)


class Economy:
    def __init__(self, industries, labor, k=50):
        """industries: dicts with name, J, emp_share, xi, zk, zf, z (Frechet scale), xi_l, zl_pow (sum of xi Zbar^(lam-1), other tasks)."""
        self.L, self.I = labor, industries
        s = 1 + (1 - lam)/th
        for q in industries:
            q["zbar"] = q["z"]*gamma(s)**(-1/(1 - lam))
            q["zl_bar"] = (q["zl_pow"]/q["xi_l"])**(1/(lam - 1)) if q["xi_l"] > 0 else 1.0
            q["mass"], rel = firm_grid(q["J"], k)
            Zi = (np.sum(q["xi"]*q["zbar"]**(lam - 1)) + q["zl_pow"])**(1/(lam - 1))
            # c_i that gives the observed employment share when nothing is automated and w = 1 (A7, with cbar = 1)
            ci = q["emp_share"]**(1/(1 - rho))*q["J"]**(1/(eta - 1))
            m = np.sum(q["mass"]*rel**(eta - 1))
            q["a"] = rel*(1/(Zi*ci))*m**(-1/(eta - 1))
            q["c0"], q["ci0"] = np.full(len(rel), 1/Zi), ci

    def solve(self, r, B=1.0, tol=1e-9, itmax=400, warm=None):
        """Wage and output with the price index as numeraire (cbar = 1). Starts from no automation unless warm is given."""
        w, Y = warm["w"] if warm else 1.0, warm["Y"] if warm else self.L
        cs = [c.copy() for c in warm["c"]] if warm else [q["c0"].copy() for q in self.I]
        cis = warm["ci"].copy() if warm else np.array([q["ci0"] for q in self.I])
        for it in range(itmax):
            old = (w, Y, cis.copy()); gap = 0
            lab_cost = 0.0; new_ci = np.empty(len(self.I)); keep = []
            for n, q in enumerate(self.I):
                Yi = q["J"]**(rho/(eta - 1))*cis[n]**(-rho)*Y
                kr = (r/q["zk"])**(1 - lam); kl = (w/q["zbar"])**(1 - lam); lab = q["xi_l"]*(w/q["zl_bar"])**(1 - lam)
                for _ in range(3):
                    scale = q["J"]**(eta/(1 - eta))*(cs[n]/q["a"]/cis[n])**(-eta)*Yi/q["a"]
                    x, sa = firm.cutoff(cs[n], w, r, q["zk"], q["zf"]*B, q["zbar"], q["xi"], scale, lam, th)
                    pk, pl = firm.shares(x, lam, th)
                    c = (np.sum(q["xi"]*(pk*kr + pl*kl), -1) + lab)**(1/(1 - lam))
                    gap = max(gap, np.max(np.abs(np.log(c/cs[n])))); cs[n] = c
                new_ci[n] = np.sum(q["mass"]*(c/q["a"])**(1 - eta))**(1/(1 - eta))
                share = (c/q["a"]/new_ci[n])**(1 - eta)                       # J times Psi_{j,i}
                keep.append((share, (np.sum(q["xi"]*pl*kl, -1) + lab)/c**(1 - lam), pk))
            J = np.array([q["J"] for q in self.I], float)
            cbar = np.sum(J**((1 - rho)/(1 - eta))*new_ci**(1 - rho))**(1/(1 - rho))
            Psi = J**((1 - rho)/(1 - eta))*(new_ci/cbar)**(1 - rho)
            lab_share = sum(P*np.sum(q["mass"]*s*ol) for P, q, (s, ol, _) in zip(Psi, self.I, keep))
            w = w/cbar; Y = w*self.L/lab_share; cis = new_ci/cbar
            gap = max(gap, abs(np.log(w/old[0])), abs(np.log(Y/old[1])), np.max(np.abs(np.log(cis/old[2]))))
            if gap < tol:
                break
        return dict(r=r, B=B, w=w, Y=Y, c=cs, ci=cis, Psi=Psi, keep=keep, cbar=cbar, iterations=it + 1, gap=gap, lab_share=lab_share)

    def adoption(self, s, cutoff=ADOPTION_CUTOFF, weigh="xi"):
        """Share of firms, and of employment, in firms that automate more than the cutoff of their vision-task varieties;
        and the average share of automated varieties over all tasks, weighted by variable cost (the blue line of Figure 5)."""
        nf = nl = f = l = blue = 0.0
        for q, P, (share, ol, pk) in zip(self.I, s["Psi"], s["keep"]):
            has = q["xi"].sum() > 0
            part = ((pk*q["xi"]).sum(-1)/q["xi"].sum() if weigh == "xi" else pk.mean(-1)) if has else np.zeros(len(share))
            firms, labor = q["J"]*q["mass"], P*q["mass"]*share*ol
            f += firms.sum(); l += labor.sum(); nf += firms[part > cutoff].sum(); nl += labor[part > cutoff].sum()
            blue += np.sum(P*q["mass"]*share*(pk*q["xi"]).sum(-1))
        return nf/f, nl/l, blue

    def calibrate(self, unweighted, weighted, lr=(-60., 40.), lb=(-60., 40.), steps=30, log=None):
        """Finds log r and log B. For each B, bisection on r for the weighted rate; then bisection on B for the unweighted one:
        a lower B raises fixed costs, which tilts adoption to large firms and lowers the unweighted rate.
        The rates move in steps (a group of firms crosses the cutoff at once), so the targets may be missed by a step: the closest pair is returned."""
        def r_for(B):
            lo, hi = lr                               # adoption falls with r
            for _ in range(steps):
                mid = (lo + hi)/2
                a = self.adoption(self.solve(np.exp(mid), np.exp(B), tol=1e-7))
                lo, hi = (mid, hi) if a[1] > weighted else (lo, mid)
            return (lo + hi)/2
        lo, hi = lb; miss = lambda q: abs(q[0]/unweighted - 1) + abs(q[1]/weighted - 1); best = None
        for _ in range(steps):
            mid = (lo + hi)/2; r = r_for(mid)
            a = self.adoption(self.solve(np.exp(r), np.exp(mid), tol=1e-7))
            if best is None or miss(a) < miss(best[2]):
                best = (r, mid, a)
            if log:
                log(f"log B {mid:.3f}, log r {r:.3f}: firms {a[0]:.4%}, employment {a[1]:.4%}")
            if abs(a[0] - unweighted) < 2e-5 and abs(a[1] - weighted) < 2e-4:
                break
            lo, hi = (lo, mid) if a[0] > unweighted else (mid, hi)
        return best

    def path(self, log_r, log_B, decline, years=range(2023, 2076)):
        out, s = [], None
        for y in years:
            s = self.solve(np.exp(log_r + np.log(1 - decline)*(y - years[0])), np.exp(log_B))      # each year from no automation
            out.append((y, *self.adoption(s), s["w"], s["Y"], s["gap"]))
        return out
