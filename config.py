"""All assumptions in one place."""
BENCHMARK = "^NSEI"
TRADING_DAYS = 252
LOOKBACK = 252            # estimation window (trading days)
MAX_WEIGHT = 0.10         # per-stock cap, long-only
COST_BPS = 10             # cost per unit of turnover (buys + sells)
SHRINK = True             # Ledoit-Wolf covariance shrinkage
CONFIDENCE = (0.95, 0.99)
VAR_WINDOW = 250          # rolling window for the VaR backtest

# Vendor adjustment error: Trent's 1:2 bonus (ex-date June 2026) was applied
# only from 1 Jan 2026 onwards, leaving a false -33% day. Rescale earlier prices.
PRICE_FIXES = [("TRENT.NS", "2026-01-01", 2 / 3)]
