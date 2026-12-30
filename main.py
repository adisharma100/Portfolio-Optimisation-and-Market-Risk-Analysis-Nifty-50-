"""Run the whole analysis:  python main.py"""
from pathlib import Path
import pandas as pd
import config
from portfolio import data, backtest, metrics, risk, plots

OUT = Path(__file__).parent / "results"


def sensitivity(R, rf):
    """Vary one assumption at a time over a common evaluation period."""
    start = backtest.rebalance_dates(R.index)
    start = start[start >= R.index[503]][0]      # enough history for 504 days
    cases = {"Base": {}, "Lookback 126d": {"lookback": 126},
             "Lookback 504d": {"lookback": 504}, "Cap 5%": {"max_weight": .05},
             "Cap 25%": {"max_weight": .25}, "No cap": {"max_weight": 1.0},
             "Cost 0 bps": {"cost_bps": 0}, "Cost 30 bps": {"cost_bps": 30},
             "Sample covariance": {"shrink": False}}
    rows = {}
    for label, kw in cases.items():
        ret, _, _ = backtest.run_backtest(R, rf, start=start, **kw)
        rows[label] = {c: metrics.sharpe(ret[c], rf.loc[ret.index]) for c in ret}
    return pd.DataFrame(rows).T, start


def main():
    OUT.mkdir(exist_ok=True)
    px = data.load_prices(verbose=True)
    R = data.daily_returns(px)
    rf = data.load_risk_free(R.index)

    returns, weights, turnover = backtest.run_backtest(R, rf)
    rf_oos = rf.loc[returns.index]
    print(f"Out of sample: {returns.index[0]:%d %b %Y} to "
          f"{returns.index[-1]:%d %b %Y} ({len(returns)} days)\n")

    perf = metrics.summary(returns, rf_oos)
    perf["Annual turnover"] = turnover.sum() / (len(returns) / config.TRADING_DAYS)
    ci = metrics.sharpe_difference_ci(returns, rf_oos)
    var = risk.risk_table(returns)
    vbt = risk.var_backtest(returns)
    yearly = returns.groupby(returns.index.year).apply(lambda x: (1 + x).prod() - 1)
    sens, sens_start = sensitivity(R, rf)

    for title, table, name in [
        ("PERFORMANCE", perf, "performance"),
        ("SHARPE DIFFERENCE vs NIFTY (95% bootstrap CI)", ci, "sharpe_ci"),
        ("CALENDAR-YEAR RETURNS (first and last are partial)", yearly, "yearly"),
        ("VaR AND EXPECTED SHORTFALL", var, "var_es"),
        ("ROLLING VaR BACKTEST", vbt, "var_backtest"),
        (f"SENSITIVITY: Sharpe from {sens_start:%b %Y}", sens, "sensitivity"),
    ]:
        print(f"--- {title} ---")
        print(table.round(4).to_string(), "\n")
        table.to_csv(OUT / f"{name}.csv",
                     index=name not in ("var_es", "var_backtest"))

    returns.to_csv(OUT / "daily_returns.csv")
    latest = pd.DataFrame({n: w.iloc[-1] for n, w in weights.items()})
    latest.sort_values("Minimum variance", ascending=False).to_csv(OUT / "latest_weights.csv")

    last = backtest.rebalance_dates(R.index)[-1]
    window = R.loc[:last].drop(columns=config.BENCHMARK).tail(config.LOOKBACK).dropna(axis=1)
    plots.all_plots(returns, rf_oos, weights, window, rf.loc[window.index],
                    config.MAX_WEIGHT, OUT)
    print(f"Tables and charts saved to {OUT}")


if __name__ == "__main__":
    main()
