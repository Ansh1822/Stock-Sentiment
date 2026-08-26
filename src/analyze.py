"""
analyze.py
-----------
Merges daily price data with daily sentiment data and answers the core
project question: does news sentiment relate to, or predict, price moves?

Produces:
  - a merged dataframe (price + sentiment, same-day and next-day return)
  - same-day and lagged (sentiment[t] vs return[t+1]) correlation
  - a toy long/short backtest: go long when sentiment > threshold,
    short (or flat) when sentiment < -threshold, compare to buy & hold
"""
import argparse
import pandas as pd
import numpy as np


def merge_price_and_sentiment(price_df: pd.DataFrame, sentiment_df: pd.DataFrame) -> pd.DataFrame:
    price_df = price_df.copy()
    sentiment_df = sentiment_df.copy()
    price_df["date"] = pd.to_datetime(price_df["date"]).dt.normalize()
    sentiment_df["date"] = pd.to_datetime(sentiment_df["date"]).dt.normalize()

    merged = price_df.merge(sentiment_df, on="date", how="left")
    merged["avg_sentiment"] = merged["avg_sentiment"].fillna(0.0)
    merged["headline_count"] = merged["headline_count"].fillna(0).astype(int)

    # next-day return: what sentiment[t] would have predicted
    merged["next_day_return"] = merged["daily_return"].shift(-1)
    return merged


def compute_correlations(merged: pd.DataFrame) -> dict:
    same_day = merged["avg_sentiment"].corr(merged["daily_return"])
    lagged = merged["avg_sentiment"].corr(merged["next_day_return"])
    return {
        "same_day_corr": round(float(same_day), 4),
        "sentiment_leads_return_by_1d_corr": round(float(lagged), 4),
    }


def backtest_sentiment_strategy(merged: pd.DataFrame, threshold: float = 0.15,
                                 allow_short: bool = False) -> pd.DataFrame:
    """
    Toy strategy: at the close on day t, look at sentiment[t]; hold that
    position for day t+1's return. This is illustrative, not investment
    advice, and ignores transaction costs, slippage, and lookahead-bias
    pitfalls you'd need to handle carefully in a real backtest.
    """
    df = merged.copy()
    position = np.where(df["avg_sentiment"] > threshold, 1,
                 np.where(df["avg_sentiment"] < -threshold, (-1 if allow_short else 0), 0))
    df["position"] = position
    df["strategy_return"] = df["position"] * df["next_day_return"].fillna(0)
    df["strategy_cum_return"] = (1 + df["strategy_return"]).cumprod() - 1
    df["buy_hold_cum_return"] = (1 + df["daily_return"].fillna(0)).cumprod() - 1
    return df


def main():
    parser = argparse.ArgumentParser(description="Analyze price/sentiment relationship")
    parser.add_argument("--prices", required=True)
    parser.add_argument("--sentiment", required=True, help="daily-aggregated sentiment CSV")
    parser.add_argument("--out", default="data/merged.csv")
    parser.add_argument("--threshold", type=float, default=0.15)
    args = parser.parse_args()

    prices = pd.read_csv(args.prices, parse_dates=["date"])
    sentiment = pd.read_csv(args.sentiment, parse_dates=["date"])

    merged = merge_price_and_sentiment(prices, sentiment)
    corrs = compute_correlations(merged)
    backtested = backtest_sentiment_strategy(merged, threshold=args.threshold)

    backtested.to_csv(args.out, index=False)
    print("Correlations:", corrs)
    print(f"Saved merged + backtested data -> {args.out}")


if __name__ == "__main__":
    main()
