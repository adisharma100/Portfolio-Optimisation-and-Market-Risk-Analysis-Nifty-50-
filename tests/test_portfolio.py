import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from portfolio import optimise as opt, metrics, risk, backtest, data


def test_min_variance_matches_closed_form():
    w = opt.min_variance(np.diag([0.01, 0.04]) / 252)
    assert np.allclose(w, [0.8, 0.2], atol=1e-4)


def test_tangency_matches_closed_form():
    mu, cov = np.array([.10, .10]) / 252, np.diag([0.01, 0.04]) / 252
    assert np.allclose(opt.tangency(mu, cov), [0.8, 0.2], atol=1e-4)


def test_cap_and_budget():
    X = np.random.default_rng(0).normal(0, .01, (300, 20))
    w = opt.min_variance(opt.ledoit_wolf(X), 0.10)
    assert np.isclose(w.sum(), 1) and w.max() <= 0.1 + 1e-8 and w.min() >= 0


def test_drawdown_counts_first_day_loss():
    assert np.isclose(metrics.drawdown(pd.Series([-0.1, 0.05])).min(), -0.1)


def test_es_at_least_var():
    r = np.random.default_rng(1).standard_t(5, 3000) * 0.01
    for fn in risk.METHODS.values():
        var, es = fn(r, 0.99)
        assert es >= var > 0


def test_no_look_ahead():
    """Changing future prices must not change earlier weights."""
    R = data.daily_returns(data.load_prices()).iloc[:400]
    rf = data.load_risk_free(R.index)
    _, w1, _ = backtest.run_backtest(R, rf)
    R2 = R.copy()
    R2.iloc[350:] *= -1
    _, w2, _ = backtest.run_backtest(R2, rf)
    cut = R.index[349]
    for name in w1:
        a, b = w1[name].loc[:cut], w2[name].loc[:cut]
        assert np.allclose(a, b.reindex(columns=a.columns))
