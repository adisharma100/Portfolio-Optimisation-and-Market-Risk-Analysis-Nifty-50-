# Portfolio Optimisation and Market Risk Analysis (Nifty 50)

Python, NumPy, pandas, SciPy, Matplotlib

## Run
    pip install -r requirements.txt
    python main.py            # tables and charts go to results/
    python -m pytest -q       # 6 tests

## Data
- `data/prices.csv`: daily dividend- and split-adjusted closes, 10 Oct 2019 to 9 Oct 2026,
  50 stocks plus the Nifty 50 index. Originally from Yahoo Finance, taken from the public
  repository github.com/ronakkatakiya123/nifty50-market-analytics (not independently verified
  against NSE).
- `data/risk_free.csv`: 3-month interbank rate for India, monthly (OECD via FRED,
  series INDIR3TIB01STM). Used as a proxy for the T-bill rate.
- Cleaning: 4 rows without a valid index or stock print are dropped; Trent's history before
  2026 is rescaled by 2/3 to repair a mis-dated 1:2 bonus adjustment.

## Method
- **Portfolios:** minimum variance, tangency (maximum Sharpe) and equal weight.
  Long-only, fully invested, 10% cap per stock, solved with SciPy SLSQP.
- **Estimates:** 252-day rolling window, Ledoit-Wolf covariance shrinkage, historical mean returns.
- **Backtest:** rebalanced at each month-end close, earning from the next day; weights drift
  in between; 10 bps cost on turnover; a stock enters only once it has a full window.
- **Risk:** 1-day VaR and Expected Shortfall (historical, normal, Student-t) at 95% and 99%,
  plus a rolling 250-day VaR backtest with the Kupiec test.

## Results (out of sample, 2 Nov 2020 to 9 Oct 2026, after costs)
| Portfolio | CAGR | Volatility | Sharpe | Max drawdown |
|---|---|---|---|---|
| Minimum variance | 12.4% | 11.8% | 0.59 | -24.4% |
| Tangency | 17.1% | 16.1% | 0.73 | -26.4% |
| Equal weight | 23.4% | 14.4% | 1.16 | -17.3% |
| Nifty 50 (price index) | 12.0% | 14.2% | 0.49 | -17.2% |

## Findings
1. Minimum variance delivered its aim, the lowest volatility and daily VaR, but it still had a
   deeper maximum drawdown than the Nifty. Low daily volatility did not mean a small drawdown.
2. Tangency beat the index on return but had the highest volatility, drawdown and turnover
   (about 6x a year). Mean returns estimated from one year of data are very noisy.
3. Equal weight ranked first on return and Sharpe. Only its Sharpe gap over the Nifty has a
   95% bootstrap interval above zero, and the biases below inflate it.
4. Results depend heavily on the period. Starting in Oct 2021 instead, the Nifty's Sharpe falls
   from 0.49 to about 0.01 and every strategy's Sharpe falls sharply (`results/sensitivity.csv`).
5. The normal model understates tail risk: at 99%, breaches were roughly double the expected
   number for all three portfolios and the index (about 1.8x to 2.4x), and the Kupiec test
   rejects it at the 5% level.

## Limitations
- **Survivorship / look-ahead in the universe:** the stocks are a recent constituent list, so
  companies that did well enough to join the index are held from 2020. This flatters all three
  portfolios, probably equal weight most. A fair test needs point-in-time constituents.
- **Dividends:** stock prices include them; the Nifty 50 price index does not. Use the Total
  Return Index for a like-for-like comparison.
- The backtest begins after the March 2020 crash, so that stress is not in the out-of-sample results.
- Demergers and other corporate actions may not be fully adjusted.
- No taxes, market impact or liquidity limits. Research exercise, not investment advice.
