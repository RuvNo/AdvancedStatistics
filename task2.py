"""
Task 2 – Basic Probabilities and Visualizations (2)
"""
import numpy as np
import math
import matplotlib.pyplot as plt
from fractions import Fraction

def S(y, e5, e6, e7, e8):
    y = float(y)
    return float(e5*math.exp(-e6*y)+e7*math.exp(-e8*y))

def pdf(y, e5, e6, e7, e8):
    # pdf = -S'(y) = e5*e6*e^{-e6 y} + e7*e8*e^{-e8 y}
    return e5 * e6 * np.exp(-e6 * y) + e7 * e8 * np.exp(-e8 * y)

def F(y, e5, e6, e7, e8):
    return 1.0 - S(y, e5, e6, e7, e8)

def quartile(p, e5, e6, e7, e8):
    step = 1e-4
    max_y = 10.0
    y = 0.0

    while y <= max_y:
        if F(y, e5, e6, e7, e8) >= p:
            return y
        y += step
    return None  # not found within range

def plot_pmf(e5, e6, e7, e8, q1, median, q3, mean, y_max):
    ys = np.linspace(0, y_max, 600)
    pdf_vals = pdf(ys, e5, e6, e7, e8)

    plt.figure(figsize=(9, 4))
    plt.plot(ys, pdf_vals)
    plt.xlim(left=0)
    plt.ylim(bottom=0)
    plt.margins(x=0)

    for x, label in [(q1, "Q1"), (median, "Median"), (q3, "Q3"), (mean, "Mean")]:
        plt.axvline(x, linestyle="--")
        plt.text(x, 3, label, rotation=90, va="top", ha="center")
        plt.text(x, -0.05, f"{x:.2f}",
                 rotation=90, va="top", ha="center", fontsize=9)

    plt.xlabel("y (hours)")
    plt.ylabel("f(y)")
    plt.title("PDF with mean and quartiles")
    plt.subplots_adjust(bottom=0.25)
    plt.tight_layout()
    plt.show()

def plot_histogram(e5, e6, e7, e8, q1, median, q3, mean, y_max):
    delta = 1.0 / 60.0
    n_bins = int(math.ceil(y_max / delta))
    mins = np.arange(n_bins, dtype=int)
    left_edges = mins * delta
    right_edges = (mins + 1) * delta
    bin_probs = np.fromiter((S(l, e5, e6, e7, e8) - S(r, e5, e6, e7, e8) for l, r in zip(left_edges, right_edges)),
                            dtype=float)
    bin_probs = np.maximum(bin_probs, 0.0)

    plt.figure(figsize=(9, 4))
    plt.bar(mins, bin_probs, width=1, align="edge")
    plt.xlim(left=0)
    plt.ylim(bottom=0)
    plt.margins(x=0)

    # for x, label in [(q1, "Q1"), (median, "Median"), (q3, "Q3"), (mean, "Mean")]:
    #     plt.axvline(x / delta, linestyle="--")
    for x, label in [(q1, "Q1"), (median, "Median"), (q3, "Q3"), (mean, "Mean")]:
        plt.axvline(x / delta, linestyle="--")
        plt.text(x / delta, 0.05, label, rotation=90, va="top", ha="center")
        plt.text(x / delta, -0.001, f"{x:.2f}",
                 rotation=90, va="top", ha="center", fontsize=9)

    plt.xlabel("minute")
    plt.ylabel("P(Y in this minute)")
    plt.title("Minute-wise probabilities with mean and quartiles")
    plt.tight_layout()
    plt.show()

def main():
    # Variables
    e5 = Fraction(31, 33)
    e6 = 3.0
    e7 = Fraction(1, 15)
    e8 = 6.0

    # 1) The probability that one needs to wait between two and four hours
    s_2 = S(2, e5, e6, e7, e8)
    s_4 = S(4, e5, e6, e7, e8)
    print(f"The time that one has to wait between two to four hours is: {s_2-s_4:.4f}")

    # 2) Statistics(mean, variance, quartiles)
    # The mean and variance do not require code for the computation
    mean = Fraction(32 / 99)  # As shown in the paper
    # Quartiles
    q1 = quartile(0.25, e5, e6, e7, e8)
    median = quartile(0.50, e5, e6, e7, e8)
    q3 = quartile(0.75, e5, e6, e7, e8)
    print(f"The quantiles are: 25%-{q1:.4f}, 50%-{median:.4f}, 75%-{q3:.4f}")

    # 3) Probability density function (PDF) curve
    # choose y_max where S(y) < 1e-3
    cutoff = 1e-3
    y_max = 0.0
    while S(y_max, e5, e6, e7, e8) > cutoff and y_max < 10:
        y_max += 0.01
    y_max = max(y_max, 3.0)

    plot_pmf(e5, e6, e7, e8, q1, median, q3, mean, y_max)

    # 4) Histogram per minute
    plot_histogram(e5, e6, e7, e8, q1, median, q3, mean, y_max)

if __name__ == "__main__":
    main()