"""
Task 4 – Hypothesis Test
"""
import numpy as np
from scipy.stats import chi2

def main():
    # Variables
    e11 = 923.0 # Not used in the computation
    e12 = 28.9
    sigma0 = e12

    # Sample from new system
    x = np.array([925, 965, 941, 917, 950, 899, 899, 924, 896, 892], dtype=float)

    # Sample stats
    n = x.size
    xbar = x.mean()
    s2 = x.var(ddof=1)  # unbiased sample variance
    s = np.sqrt(s2)

    # Chi-square test for variance increase
    df = n - 1
    T = (df * s2) / (sigma0 ** 2)
    alpha = 0.05
    crit = chi2.ppf(1 - alpha, df)
    p_value = 1 - chi2.cdf(T, df)  # one-sided upper-tail p-value

    print(f"n = {n}")
    print(f"mean = {xbar:.2f} g")
    print(f"sample sd = {s:.2f} g")
    print(f"sample variance = {s2:.2f} g^2")
    print(f"Test statistic T = {T:.2f} (chi^2 with df={df})")
    print(f"Critical value @ alpha=0.05: {crit:.2f}")
    print(f"p-value (one-sided, variance > sigma0^2): {p_value:.2f}")

    if T >= crit:
        print("Decision: Reject H0 → evidence of increased variance (less constant).")
    else:
        print("Decision: Do NOT reject H0 → no evidence of increased variance.")

if __name__ == "__main__":
    main()