"""
Task 5 – Regularized Regression
"""
import numpy as np
import matplotlib.pyplot as plt

def S(a, y, X):
    """ (y - Xa)^T (y - Xa) """
    r = y - X @ a
    return float(r @ r)

def grad_S(a, y, X):
    return -2 * (X.T @ y) + 2 * (X.T @ (X @ a))

def normalize(x):
    mu_x = x.mean()
    std_x = x.std(ddof=0)
    return (x - mu_x) / std_x

def predict(coeffs, x_new, mu_x, std_x):
    z_new = (np.asarray(x_new, float) - mu_x) / std_x
    Phi = np.vstack([z_new ** k for k in range(len(coeffs))]).T
    return Phi @ coeffs

def ridge_solve(lam, X, XtX, Xty):
    """ (XtX + λD) a = Xty, with no penalty on intercept """
    D = np.eye(X.shape[1])
    D[0, 0] = 0.0  # do NOT penalize intercept
    A = XtX + lam * D
    return np.linalg.solve(A, Xty)

def main():
    # Variables
    e16 = [
        (-19, -47194857734887.51),
        (18, -23600840456179.53),
        (14, -1791581137886.38),
        (0, -4.17),
        (-17, -14841742096054.55),
        (3, -204869.15),
        (16, -7001509596018.79),
        (10, -58002462799.15),
        (-12, -462876493918.45),
        (7, -1589714232.04),
        (5, -49077743.06),
        (-18, -27734640671191.44),
        (15, -3765745621781.10),
        (20, -69351789742698.79),
        (13, -862481441956.47),
        (11, -159936767752.94),
        (-8, -8690919951.43),
        (17, -13581101548698.26),
        (-4, -9822575.00),
        (8, -6067768654.12),
        (-16, -8380748367380.72),
        (-11, -205992396260.21),
        (4, -4642866.60),
        (2, -2031.24),
        (19, -39603541717518.41),
        (-9, -26822163118.99),
    ]

    x = np.array([p[0] for p in e16], dtype=float)
    y = np.array([p[1] for p in e16], dtype=float)
    degree = 12  # 12th-degree polynomial -> 13 coefficients

    # 1) Standardize x to improve conditioning
    mu_x = x.mean()
    std_x = x.std(ddof=0)
    z = normalize(x)

    # 2) Build design matrix X
    X = np.vstack([z ** k for k in range(degree + 1)]).T

    # 3) Compute X^T X and X^T y (normal equations pieces)
    XtX = X.T @ X
    Xty = X.T @ y

    # 4) Solve the normal equations
    a_ols = np.linalg.solve(XtX, Xty)

    # 5) Get ridge results for different lambda levels
    lambda_grid = [0.0, 1e-6, 1e-4, 1e-2, 1.0, 10.0, 100.0, 1e3, 1e5]
    solutions = {"OLS": a_ols}
    for lam in lambda_grid[1:]:
        solutions[f"Ridge λ={lam:g}"] = ridge_solve(lam, X, XtX, Xty)

    # 6) Plot results
    x_min, x_max = x.min(), x.max()
    x_grid = np.linspace(x_min - 1, x_max + 1, 400)
    preds = {name: predict(coeffs, x_grid, mu_x, std_x) for name, coeffs in solutions.items()}

    plt.figure(figsize=(9, 6))
    plt.scatter(x, y, s=20, label="Data points")
    ax = plt.gca()
    ax.yaxis.get_offset_text().set_visible(False)
    for name, yhat in preds.items():
        plt.plot(x_grid, yhat, label=name)
    plt.xlabel("x")
    plt.ylabel("y (×1e14)")
    plt.legend(loc="best")
    plt.grid(True, alpha=0.3)
    plt.show()

    # 7) Print results
    print("Shapes -> X:", X.shape, "XtX:", XtX.shape, "Xty:", Xty.shape)
    print("cond(XtX) ≈", np.linalg.cond(XtX))
    print("\nOLS coefficients (standardized basis):")
    print(a_ols)

if __name__ == "__main__":
    main()
