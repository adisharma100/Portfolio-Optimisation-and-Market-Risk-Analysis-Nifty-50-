"""Load and clean prices and the risk-free rate."""
from pathlib import Path
import pandas as pd
import config

DATA = Path(__file__).resolve().parents[1] / "data"


def load_prices(path=DATA / "prices.csv", verbose=False):
    px = pd.read_csv(path, parse_dates=["Date"], index_col="Date").sort_index()
    for ticker, date, factor in config.PRICE_FIXES:
        date = pd.Timestamp(date)
        before = px.index[px.index < date]
        if ticker in px and len(before) and date in px.index:
            ratio = px.at[date, ticker] / px.at[before[-1], ticker]
            if ratio < 0.75:          # apply only if the false jump is still there
                px.loc[before, ticker] *= factor
    # Drop days without an index print, and stale days where most stocks are flat
    no_index = px[config.BENCHMARK].isna()
    stale = px.drop(columns=config.BENCHMARK).diff().eq(0).mean(axis=1) > 0.6
    if verbose:
        print(f"Dropped {int((no_index | stale).sum())} bad/special-session rows")
    return px[~(no_index | stale)]


def daily_returns(px):
    return px.pct_change(fill_method=None).iloc[1:]


def load_risk_free(dates, path=DATA / "risk_free.csv"):
    """Daily risk-free return. Each day uses the PREVIOUS month's average rate,
    so nothing unknown at the time is used."""
    rf = pd.read_csv(path)
    s = pd.Series(rf.annual_rate_pct.values / 100,
                  index=pd.PeriodIndex(rf.month, freq="M"))
    months = dates.to_period("M") - 1
    s = s.reindex(s.index.union(months.unique())).sort_index().ffill().bfill()
    return pd.Series(s.reindex(months).values / config.TRADING_DAYS, index=dates)
