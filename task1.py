"""
Task 1 – Basic Probabilities and Visualizations (1)

Parameterization:
  N ~ NegBin(r, p),  PMF: P(N=n) = C(n+r-1, n) (1-p)^n p^r,  n = 0,1,2,...
Mean/Var:
  E[N] = r(1-p)/p,   Var[N] = r(1-p)/p^2
"""
import math
import numpy as np
import matplotlib.pyplot as plt

def nb_pmf(n, k, p):
    return math.comb(n + k - 1, n) * (p ** k) * ((1.0 - p) ** n)

def compute_mean(k, p):
    return k * (1 - p) / p

def compute_median(probs):
    cdf_run = 0.0
    res = None
    for i, q in enumerate(probs):
        cdf_run += q
        if cdf_run >= 0.5:
            res = i
            break
    return res

def get_probs(mean, k, p):
    probs = []
    cdf = 0.0
    n = 0

    while True:
        q = nb_pmf(n, k, p)
        probs.append(q)
        cdf += q

        # stop if we're past decrease start and pmf<0.005
        if n >= math.floor(mean) and q < 0.005:
            n_max = n
            break
        n += 1
        # safety bound
        if n > 10000:
            raise RuntimeError("n grew too large.")

    return probs, n_max

def plot_results(n_max, probs, mean, median, k, p):
    # Plot results
    xs = np.arange(0, n_max + 1)
    ys = np.array(probs[:n_max + 1])

    plt.figure(figsize=(10, 5))
    plt.bar(xs, ys)
    plt.axvline(mean, linestyle="--", label=f"Mean ≈ {mean:.2f}", color="red")
    plt.axvline(median, linestyle="-.", label=f"Median = {median}", color="green")
    plt.title(f"Negative Binomial NB(k={k}, p={p})")
    plt.xlabel("n (meteorites)")
    plt.ylabel("P(N=n)")
    plt.legend()
    plt.text(n_max, ys[-1], f" P<{0.005} at n>={n_max}", ha='right', va='bottom', rotation=90)
    plt.show()

def main():
    # Variables
    k = 67  # ξ2
    p = 0.44  # ξ3

    mean = compute_mean(k, p)
    probs, n_max = get_probs(mean, k, p)
    median = compute_median(probs)
    plot_results(n_max, probs, mean, median, k, p)

    # Print numeric outputs
    print(probs)
    print(mean)
    print(median)
    print(n_max)

if __name__ == "__main__":
    main()
