"""Value at Risk and Expected Shortfall. Losses are reported as positive numbers."""
import numpy as np
import pandas as pd
from scipy import stats
import config


def historical(r, c):
    loss = -np.asarray(r)
    var = np.quantile(loss, c)
    return var, loss[loss >= var].mean()


def normal(r, c):
    mu, sd = np.mean(r), np.std(r, ddof=1)
    z = stats.norm.ppf(c)
    return -mu + sd * z, -mu + sd * stats.norm.pdf(z) / (1 - c)


def student_t(r, c):
    nu, loc, scale = stats.t.fit(r)
    q = stats.t.ppf(c, nu)
    es = stats.t.pdf(q, nu) / (1 - c) * (nu + q**2) / (nu - 1)
    return -loc + scale * q, -loc + scale * es


METHODS = {"Historical": historical, "Normal": normal, "Student-t": student_t}


def risk_table(returns):
    rows = []
    for name, r in returns.items():
        for method, fn in METHODS.items():
            for c in config.CONFIDENCE:
                var, es = fn(r.values, c)
                rows.append((name, method, f"{c:.0%}", var, es))
    return pd.DataFrame(rows, columns=["Portfolio", "Method", "Confidence",
                                       "1-day VaR", "1-day ES"])


def kupiec_pvalue(breaches, n, p):
    """Likelihood-ratio test that the observed breach rate equals p."""
    def loglik(q):
        a = breaches * np.log(q) if breaches else 0.0
        b = (n - breaches) * np.log(1 - q) if n - breaches else 0.0
        return a + b
    lr = -2 * (loglik(p) - loglik(breaches / n))
    return stats.chi2.sf(lr, 1)


def rolling_var(r, c, method, window=config.VAR_WINDOW):
    """Forecast for day t uses only the previous `window` days."""
    if method == "Historical":
        return (-r).rolling(window).quantile(c).shift(1)
    mean, sd = r.rolling(window).mean(), r.rolling(window).std()
    return (-mean + sd * stats.norm.ppf(c)).shift(1)


def var_backtest(returns):
    rows = []
    for name, r in returns.items():
        for method in ("Historical", "Normal"):
            for c in config.CONFIDENCE:
                var = rolling_var(r, c, method).dropna()
                hits = int((-r.loc[var.index] > var).sum())
                n = len(var)
                rows.append((name, method, f"{c:.0%}", n, hits, n * (1 - c),
                             kupiec_pvalue(hits, n, 1 - c)))
    return pd.DataFrame(rows, columns=["Portfolio", "Method", "Confidence", "Days",
                                       "Breaches", "Expected", "Kupiec p-value"])
