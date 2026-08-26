"""
main.py
--------
End-to-end pipeline: fetch prices -> fetch/score news -> merge -> analyze -> visualize.

Real run (needs internet + yfinance installed):
    python main.py --ticker AAPL --start 2022-01-01 --end 2024-01-01 \
        --news-csv path/to/kaggle_news.csv

Demo run (no internet needed, synthetic data, proves the pipeline works):
    python main.py --demo --ticker DEMO
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from fetch_news import generate_synthetic_headlines, load_kaggle_csv
from sentiment import score_headlines, daily_sentiment
from analyze import merge_price_and_sentiment, compute_correlations, backtest_sentiment_strategy
from visualize import plot_price_and_sentiment, plot_backtest


def generate_synthetic_prices(dates: pd.DatetimeIndex, seed: int = 42,
                               sentiment_walk: np.ndarray = None) -> pd.DataFrame:
    """Fake OHLCV series whose returns are nudged by the same hidden sentiment
    walk used for the synthetic headlines, so the demo has a real signal to find."""
    rng = np.random.default_rng(seed)
    n = len(dates)
    base_returns = rng.normal(0.0003, 0.012, size=n)
    if sentiment_walk is not None:
        # next day's return is partly driven by today's "true" sentiment
        influence = np.roll(sentiment_walk, 1) * 0.01
        influence[0] = 0
        base_returns = base_returns + influence
    price = 150 * np.cumprod(1 + base_returns)
    df = pd.DataFrame({
        "date": dates,
        "open": price * (1 - rng.uniform(0, 0.003, n)),
        "high": price * (1 + rng.uniform(0, 0.006, n)),
        "low": price * (1 - rng.uniform(0, 0.006, n)),
        "close": price,
        "volume": rng.integers(1_000_000, 8_000_000, n),
    })
    df["daily_return"] = df["close"].pct_change()
    return df


def run_demo(ticker: str, start: str, end: str, outdir: str, datadir: str, threshold: float):
    dates = pd.bdate_range(start, end)

    rng = np.random.default_rng(42)
    sentiment_walk = np.clip(np.cumsum(rng.normal(0, 0.15, size=len(dates))), -1, 1)

    prices = generate_synthetic_prices(dates, sentiment_walk=sentiment_walk)
    headlines = generate_synthetic_headlines(ticker, dates)

    scored = score_headlines(headlines, backend="lexicon")
    daily = daily_sentiment(scored)

    merged = merge_price_and_sentiment(prices, daily)
    corrs = compute_correlations(merged)
    backtested = backtest_sentiment_strategy(merged, threshold=threshold)

    os.makedirs(datadir, exist_ok=True)
    os.makedirs(outdir, exist_ok=True)
    prices.to_csv(f"{datadir}/prices.csv", index=False)
    scored.to_csv(f"{datadir}/news_scored.csv", index=False)
    backtested.to_csv(f"{datadir}/merged.csv", index=False)

    plot_price_and_sentiment(backtested, ticker, f"{outdir}/price_vs_sentiment.png")
    plot_backtest(backtested, ticker, f"{outdir}/strategy_vs_buyhold.png")

    total_headlines = len(headlines)
    strat_final = backtested["strategy_cum_return"].iloc[-1] * 100
    bh_final = backtested["buy_hold_cum_return"].iloc[-1] * 100

    print("=" * 60)
    print(f"DEMO RUN ({ticker}, synthetic data, {len(dates)} trading days, {total_headlines} headlines)")
    print("=" * 60)
    print(f"Same-day correlation (sentiment vs return):        {corrs['same_day_corr']}")
    print(f"Lagged correlation (sentiment[t] vs return[t+1]):   {corrs['sentiment_leads_return_by_1d_corr']}")
    print(f"Sentiment-strategy cumulative return:               {strat_final:.2f}%")
    print(f"Buy & hold cumulative return:                       {bh_final:.2f}%")
    print(f"\nCharts saved to {outdir}/")
    print(f"Data saved to {datadir}/")


def run_real(ticker: str, start: str, end: str, news_csv: str, outdir: str, datadir: str, threshold: float):
    from fetch_prices import fetch_price_history  # imports yfinance, so only needed here

    prices = fetch_price_history(ticker, start, end)
    headlines = load_kaggle_csv(news_csv)
    scored = score_headlines(headlines, backend="lexicon")
    daily = daily_sentiment(scored)

    merged = merge_price_and_sentiment(prices, daily)
    corrs = compute_correlations(merged)
    backtested = backtest_sentiment_strategy(merged, threshold=threshold)

    os.makedirs(datadir, exist_ok=True)
    os.makedirs(outdir, exist_ok=True)
    backtested.to_csv(f"{datadir}/merged.csv", index=False)
    plot_price_and_sentiment(backtested, ticker, f"{outdir}/price_vs_sentiment.png")
    plot_backtest(backtested, ticker, f"{outdir}/strategy_vs_buyhold.png")

    print("Correlations:", corrs)
    print(f"Charts saved to {outdir}/, data saved to {datadir}/")


def main():
    parser = argparse.ArgumentParser(description="Stock price vs news sentiment pipeline")
    parser.add_argument("--ticker", default="DEMO", help="e.g. AAPL, TCS.NS, or DEMO")
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2024-01-01")
    parser.add_argument("--news-csv", default=None, help="Path to a Kaggle news CSV (real mode)")
    parser.add_argument("--demo", action="store_true", help="Run with synthetic data, no internet needed")
    parser.add_argument("--outdir", default="outputs")
    parser.add_argument("--datadir", default="data")
    parser.add_argument("--threshold", type=float, default=0.15,
                         help="abs(sentiment) above which the toy strategy takes a position")
    args = parser.parse_args()

    if args.demo or not args.news_csv:
        run_demo(args.ticker, args.start, args.end, args.outdir, args.datadir, args.threshold)
    else:
        run_real(args.ticker, args.start, args.end, args.news_csv, args.outdir, args.datadir, args.threshold)


if __name__ == "__main__":
    main()
