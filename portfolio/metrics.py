"""Performance statistics."""
import numpy as np
import pandas as pd
from config import TRADING_DAYS as N


def drawdown(r):
    wealth = (1 + r).cumprod()
    peak = wealth.cummax().clip(lower=1.0)   # initial capital counts as a peak
    return wealth / peak - 1


def sharpe(r, rf):
    e = r - rf
    return e.mean() / e.std() * np.sqrt(N)


def summary(returns, rf, benchmark="Nifty 50"):
    rows = {}
    b = returns[benchmark] - rf
    for name, r in returns.items():
        e = r - rf
        downside = np.sqrt((np.minimum(e, 0) ** 2).mean())
        beta = e.cov(b) / b.var()
        active = r - returns[benchmark]
        te = active.std() * np.sqrt(N)
        cagr = (1 + r).prod() ** (N / len(r)) - 1
        mdd = drawdown(r).min()
        rows[name] = {
            "CAGR": cagr,
            "Volatility": r.std() * np.sqrt(N),
            "Sharpe": sharpe(r, rf),
            "Sortino": e.mean() / downside * np.sqrt(N),
            "Max drawdown": mdd,
            "Calmar": cagr / abs(mdd),
            "Beta": beta,
            "Alpha (ann.)": (e.mean() - beta * b.mean()) * N,
            "Tracking error": te,
            "Information ratio": active.mean() * N / te if te > 0 else np.nan,
        }
    return pd.DataFrame(rows).T


def sharpe_difference_ci(returns, rf, benchmark="Nifty 50", block=21,
                         draws=5000, seed=42):
    """95% circular block-bootstrap interval for (strategy - benchmark) Sharpe."""
    rng = np.random.default_rng(seed)
    E = returns.sub(rf, axis=0).values
    n = len(E)
    k = int(np.ceil(n / block))
    diffs = np.empty((draws, E.shape[1]))
    for d in range(draws):
        idx = (rng.integers(0, n, k)[:, None] + np.arange(block)).ravel()[:n] % n
        s = E[idx]
        sr = s.mean(axis=0) / s.std(axis=0, ddof=1) * np.sqrt(N)
        diffs[d] = sr - sr[returns.columns.get_loc(benchmark)]
    lo, hi = np.percentile(diffs, [2.5, 97.5], axis=0)
    point = [sharpe(returns[c], rf) - sharpe(returns[benchmark], rf) for c in returns]
    return pd.DataFrame({"Sharpe diff": point, "CI low": lo, "CI high": hi},
                        index=returns.columns).drop(benchmark)
