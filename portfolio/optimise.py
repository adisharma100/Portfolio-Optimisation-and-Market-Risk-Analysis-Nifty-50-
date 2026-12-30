"""Long-only, fully invested portfolio construction with SciPy."""
import numpy as np
from scipy.optimize import minimize


def ledoit_wolf(X):
    """Ledoit-Wolf shrinkage of the sample covariance towards a scaled identity."""
    X = X - X.mean(axis=0)
    n, p = X.shape
    S = X.T @ X / n
    target = np.trace(S) / p * np.eye(p)
    d2 = np.sum((S - target) ** 2)
    b2 = sum(np.sum((np.outer(x, x) - S) ** 2) for x in X) / n**2
    delta = 0.0 if d2 == 0 else min(b2, d2) / d2
    return delta * target + (1 - delta) * S


def _solve(objective, gradient, n, max_weight):
    cap = max(max_weight, 1.0 / n)
    for ftol in (1e-12, 1e-10, 1e-8):      # relax only if the line search stalls
        res = minimize(
            objective, np.full(n, 1 / n), jac=gradient, method="SLSQP",
            bounds=[(0, cap)] * n,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1,
                         "jac": lambda w: np.ones(n)},
            options={"maxiter": 1000, "ftol": ftol},
        )
        if res.success:
            break
    else:
        raise RuntimeError(f"Optimiser failed: {res.message}")
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def min_variance(cov, max_weight=1.0):
    C = cov * 252                      # annualise for better solver scaling
    return _solve(lambda w: w @ C @ w, lambda w: 2 * C @ w, len(C), max_weight)


def tangency(mu_excess, cov, max_weight=1.0):
    """Maximum Sharpe ratio portfolio. Falls back to minimum variance when no
    stock has a positive expected excess return."""
    if np.max(mu_excess) <= 0:
        return min_variance(cov, max_weight)
    m, C = mu_excess * 252, cov * 252

    def neg_sharpe(w):
        return -(w @ m) / np.sqrt(w @ C @ w)

    def grad(w):
        vol = np.sqrt(w @ C @ w)
        return -(m / vol - (w @ m) * (C @ w) / vol**3)

    return _solve(neg_sharpe, grad, len(m), max_weight)


def equal_weight(n):
    return np.full(n, 1 / n)
