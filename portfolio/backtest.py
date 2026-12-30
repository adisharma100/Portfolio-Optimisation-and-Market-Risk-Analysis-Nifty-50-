"""Rolling-window, monthly-rebalanced, out-of-sample backtest."""
import numpy as np
import pandas as pd
import config
from . import optimise as opt

NAMES = ["Minimum variance", "Tangency", "Equal weight"]


def rebalance_dates(index):
    """Last trading day of each month."""
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby(index.to_period("M")).last())


def run_backtest(returns, rf, lookback=config.LOOKBACK,
                 max_weight=config.MAX_WEIGHT, cost_bps=config.COST_BPS,
                 shrink=config.SHRINK, start=None):
    """Weights use data up to the close of day t; they earn from day t+1."""
    stocks = returns.drop(columns=config.BENCHMARK)
    pos = {d: i for i, d in enumerate(returns.index)}
    dates = [d for d in rebalance_dates(returns.index)
             if pos[d] + 1 >= lookback and pos[d] + 1 < len(returns)
             and (start is None or d >= start)]
    daily = {n: {} for n in NAMES}
    weights = {n: {} for n in NAMES}
    turnover = {n: {} for n in NAMES}
    held = {n: pd.Series(dtype=float) for n in NAMES}

    for k, d in enumerate(dates):
        i = pos[d]
        window = stocks.iloc[i + 1 - lookback: i + 1]
        window = window.dropna(axis=1)            # need a full history
        X = window.values
        excess = X - rf.iloc[i + 1 - lookback: i + 1].values[:, None]
        cov = opt.ledoit_wolf(X) if shrink else np.cov(X, rowvar=False)
        targets = {
            "Minimum variance": opt.min_variance(cov, max_weight),
            "Tangency": opt.tangency(excess.mean(axis=0), cov, max_weight),
            "Equal weight": opt.equal_weight(X.shape[1]),
        }
        end = pos[dates[k + 1]] if k + 1 < len(dates) else len(returns) - 1
        period = stocks.iloc[i + 1: end + 1][window.columns].fillna(0.0)

        for name, w0 in targets.items():
            new = pd.Series(w0, index=window.columns)
            trade = new.sub(held[name], fill_value=0).abs().sum()
            w = w0.copy()
            for j, (day, r) in enumerate(zip(period.index, period.values)):
                gross = w @ r
                cost = trade * cost_bps / 1e4 if j == 0 else 0.0
                daily[name][day] = (1 - cost) * (1 + gross) - 1
                w = w * (1 + r) / (1 + gross)     # weights drift with prices
            held[name] = pd.Series(w, index=window.columns)
            weights[name][d] = new
            turnover[name][d] = trade

    out = pd.DataFrame(daily)
    out["Nifty 50"] = returns.loc[out.index, config.BENCHMARK]
    weights = {n: pd.DataFrame(v).T.fillna(0.0) for n, v in weights.items()}
    return out, weights, pd.DataFrame(turnover)
