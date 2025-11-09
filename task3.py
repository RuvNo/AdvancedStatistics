"""
Task 3 – Transformed Random Variables
"""
import numpy as np

def main():
    # Variables
    e9 = 2
    e10 = np.array([45, 2, 95, 163, 90])

    # MLE for θ (from formula θ̂ = mean(T) / 14)
    theta_hat = e10.mean() / 14

    # Expected total bandwidth for dual-router system (E[T] = 14θ̂)
    E_T = 14 * theta_hat

    print(f"Sample mean of T: {e10.mean():.2f}")
    print(f"MLE θ̂ = {theta_hat:.6f}")
    print(f"Expected total bandwidth E[T] = {E_T:.2f}")

if __name__ == "__main__":
    main()
