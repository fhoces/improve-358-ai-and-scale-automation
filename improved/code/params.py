"""Every number printed in the paper that the chain uses, with its page (draft of 13 July 2026)."""
LAMBDA = 0.5          # elasticity between tasks, Table 1, p. 29
ETA = 4.0             # elasticity between firms, Table 1
RHO = 0.8             # elasticity between industries, Table 1
THETA = 1.3           # Frechet shape of labor productivity, Table 1
PARETO = 3.7          # shape of firm productivity, Table 1 (recomputed by b1_firm_sizes.py)
ANNUAL_DECLINE = 0.264        # fall in the price of compute per year, p. 30 (Table 1: log change -0.31)
ANNUAL_DECLINE_ALT = 0.740    # not used here: with algorithmic progress, p. 30 (Table 1: -1.35)
LOG_R = -14.9         # calibrated log price of compute, Table 1 (units not stated: calibrated again here)
LOG_B = -17.0         # calibrated log fixed-cost shifter, Table 1 (same)
TARGET_UNWEIGHTED = 0.005     # Business Trends and Outlook Survey, September 2023, Table 1
TARGET_WEIGHTED = 0.024       # same, weighted by employment
ADOPTION_CUTOFF = 0.10        # a firm adopts when more than 10% of its vision-task varieties are automated, p. 33
# Table A1, p. A14: log loss = b0 + b1 log e + b2 log x + b3 log e log x + b4 / x + b5 e log e   (Equation A29)
BETA_H = dict(b0=0.505, b1=0.282, b2=0.210, b3=0.126, b4=-1.754, b5=0.356)
# Table A2, p. A15: log psi_f = psi_f0 + psi_f1 log x ;  log alpha_f = alpha_f0 + alpha_f1 log x   (Equation 39)
SCALING = dict(psi_m0=4.29, psi_m1=-3.88, alpha_m0=-1.92, alpha_m1=-0.09,
               psi_d0=-2.50, psi_d1=-1.10, alpha_d0=-0.42, alpha_d1=-0.08, log_h_min=-27.06, delta=5.11)      # delta (repeated passes over the data) is not used: see out/choices.tsv
# Results to compare with
PRINTED = {"unweighted": {2023: 0.006, 2025: 0.047, 2035: 0.228}, "weighted": {2023: 0.024, 2025: 0.122, 2035: 0.595}}
