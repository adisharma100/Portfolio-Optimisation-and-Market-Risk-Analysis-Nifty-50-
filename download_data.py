"""Optional: refresh data/prices.csv from Yahoo Finance (pip install yfinance)."""
import pandas as pd
import yfinance as yf

tickers = list(pd.read_csv("data/prices.csv", nrows=0).columns[1:])
raw = yf.download(tickers, start="2019-10-10", auto_adjust=False, progress=False)
px = raw["Adj Close"][tickers]
missing = [t for t in tickers if px[t].isna().all()]
if px.empty or missing:
    raise SystemExit(f"Download incomplete, file left unchanged. Missing: {missing}")
px.index.name = "Date"
px.round(4).to_csv("data/prices.csv")
print("Saved", px.shape, "up to", px.index[-1].date())
print("Add new months to data/risk_free.csv, and check for new corporate actions.")
