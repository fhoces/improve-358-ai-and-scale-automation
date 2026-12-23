"""From a task's error tolerance e and number of classes x to the compute needed to train and run a model.
Equations 35 to 39 and A29, Lemma 1. Compute is in the paper's units (model size times training data)."""
import numpy as np
from params import BETA_H as H, SCALING as S


def loss(e, x):
    """Equation A29: cross-entropy loss that goes with an error rate e when there are x classes."""
    le, lx = np.log(e), np.log(x)
    return np.exp(H["b0"] + H["b1"]*le + H["b2"]*lx + H["b3"]*le*lx + H["b4"]/x + H["b5"]*e*le)


def shifters(x):
    lx = np.log(x)
    return (np.exp(S["psi_m0"] + S["psi_m1"]*lx), np.exp(S["alpha_m0"] + S["alpha_m1"]*lx),
            np.exp(S["psi_d0"] + S["psi_d1"]*lx), np.exp(S["alpha_d0"] + S["alpha_d1"]*lx))


def log_productivity(e, x):
    """Lemma 1 in logs: (log z_K, log z_K^f), before the shifter B of Section 4.1."""
    e, x = np.asarray(e, float), np.asarray(x, float)
    pm, am, pd, ad = shifters(x)
    lh = np.log(loss(e, x) - np.exp(S["log_h_min"]))
    sm, sd = np.log(am/(ad + am)), np.log(ad/(ad + am))
    lzk = np.log(pm) + sd/am + lh/am
    lzf = np.log(pd) + np.log(pm) - np.log(6) + sm/ad + sd/am + lh*(1/am + 1/ad)
    return lzk, lzf


def log10_training_cost(e, x):
    return -log_productivity(e, x)[1]/np.log(10)


def by_minimization(e, x):
    """The same two numbers from a numerical solution of Equation 36, to check the algebra of Lemma 1."""
    from scipy.optimize import minimize_scalar
    pm, am, pd, ad = shifters(x)
    h = loss(e, x) - np.exp(S["log_h_min"])

    def cost(s):                     # s = share of the loss that comes from model size
        s = 1/(1 + np.exp(-s))
        lm = -np.log(pm) - np.log(s*h)/am
        ld = -np.log(pd) - np.log((1-s)*h)/ad
        return np.log(6) + lm + ld
    r = minimize_scalar(cost, bounds=(-15, 15), method="bounded", options=dict(xatol=1e-10))
    s = 1/(1 + np.exp(-r.x))
    return np.log(pm) + np.log(s*h)/am, -r.fun
