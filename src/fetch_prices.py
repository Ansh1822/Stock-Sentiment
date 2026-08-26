"""
fetch_prices.py
----------------
Pulls historical OHLCV data for a ticker using yfinance and saves it to CSV.

Works for US tickers (AAPL, TSLA, ...) and Indian NSE tickers (RELIANCE.NS, TCS.NS, ...).

Usage:
    python src/fetch_prices.py --ticker AAPL --start 2022-01-01 --end 2024-01-01
"""
import argparse
import os
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None


def fetch_price_history(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download daily OHLCV data for `ticker` between `start` and `end`."""
    if yf is None:
        raise ImportError(
            "yfinance is not installed. Run: pip install yfinance"
        )

    df = yf.download(ticker, start=start, end=end, progress=False)
    if df.empty:
        raise ValueError(
            f"No data returned for '{ticker}'. Check the ticker symbol "
            f"(Indian stocks need the '.NS' suffix, e.g. RELIANCE.NS)."
        )

    df = df.reset_index()
    df.columns = [str(c).lower() if not isinstance(c, tuple) else str(c[0]).lower()
                  for c in df.columns]
    df["daily_return"] = df["close"].pct_change()
    df["ticker"] = ticker
    return df


def main():
    parser = argparse.ArgumentParser(description="Fetch historical stock prices via yfinance")
    parser.add_argument("--ticker", required=True, help="e.g. AAPL, TSLA, RELIANCE.NS, TCS.NS")
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2024-01-01")
    parser.add_argument("--out", default=None, help="Output CSV path")
    args = parser.parse_args()

    df = fetch_price_history(args.ticker, args.start, args.end)

    out_path = args.out or f"data/{args.ticker.replace('.', '_')}_prices.csv"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()
