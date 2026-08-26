"""
fetch_news.py
--------------
Loads news headlines tied to dates/tickers.

Real usage: download a Kaggle dataset such as "Massive Stock News Analysis DB
for NLP Backtest" or "Stock Market Sentiment Dataset", then point
`load_kaggle_csv()` at the CSV. Expected columns (rename to match if needed):
    date, headline, ticker (optional)

Demo usage: `generate_synthetic_headlines()` creates a plausible fake
headline stream so the rest of the pipeline (sentiment -> correlation ->
backtest) can be built and tested without waiting on a download/API key.
"""
import argparse
import os
import random
import pandas as pd
import numpy as np


def load_kaggle_csv(path: str, date_col="date", headline_col="headline") -> pd.DataFrame:
    """Load a Kaggle-style news CSV and normalize column names."""
    df = pd.read_csv(path)
    df = df.rename(columns={date_col: "date", headline_col: "headline"})
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df[["date", "headline"]]


# ---- Demo mode: synthetic headlines correlated with a hidden sentiment walk ----

_POS_TEMPLATES = [
    "{co} beats earnings expectations, shares jump",
    "{co} announces record quarterly revenue",
    "Analysts upgrade {co} to 'buy' on strong outlook",
    "{co} unveils new product to strong investor demand",
    "{co} signs major new partnership deal",
]
_NEG_TEMPLATES = [
    "{co} misses earnings estimates, stock slides",
    "{co} faces regulatory scrutiny over practices",
    "Analysts downgrade {co} citing weak guidance",
    "{co} announces layoffs amid cost-cutting drive",
    "{co} recalls product after quality concerns",
]
_NEU_TEMPLATES = [
    "{co} to present at upcoming investor conference",
    "{co} reshuffles executive leadership team",
    "{co} maintains guidance for fiscal year",
    "Market watchers weigh in on {co}'s next move",
    "{co} files routine annual report",
]


def generate_synthetic_headlines(ticker: str, dates: pd.DatetimeIndex, seed: int = 42,
                                  headlines_per_day: tuple = (0, 3)) -> pd.DataFrame:
    """
    Create a fake but internally-consistent headline stream: each day's
    "true" sentiment is a slow random walk, and headlines are sampled to
    match it, so a sentiment/price correlation analysis has something
    real to find. This is ONLY for demonstrating the pipeline end-to-end.
    """
    rng = np.random.default_rng(seed)
    co = ticker.split(".")[0]

    n = len(dates)
    sentiment_walk = np.cumsum(rng.normal(0, 0.15, size=n))
    sentiment_walk = np.clip(sentiment_walk, -1, 1)

    rows = []
    for i, d in enumerate(dates):
        n_headlines = rng.integers(headlines_per_day[0], headlines_per_day[1] + 1)
        for _ in range(n_headlines):
            p = sentiment_walk[i]
            probs = np.array([
                max(p, 0) + 0.1,          # positive weight
                max(-p, 0) + 0.1,         # negative weight
                0.6,                      # neutral weight (baseline noise)
            ])
            probs = probs / probs.sum()
            bucket = rng.choice(["pos", "neg", "neu"], p=probs)
            template = rng.choice({"pos": _POS_TEMPLATES, "neg": _NEG_TEMPLATES,
                                    "neu": _NEU_TEMPLATES}[bucket])
            rows.append({"date": d, "headline": template.format(co=co)})

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Load or generate news headlines")
    parser.add_argument("--kaggle-csv", default=None, help="Path to a downloaded Kaggle news CSV")
    parser.add_argument("--demo", action="store_true", help="Generate synthetic headlines instead")
    parser.add_argument("--ticker", default="DEMO")
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2024-01-01")
    parser.add_argument("--out", default="data/news.csv")
    args = parser.parse_args()

    if args.kaggle_csv:
        df = load_kaggle_csv(args.kaggle_csv)
    elif args.demo:
        dates = pd.bdate_range(args.start, args.end)
        df = generate_synthetic_headlines(args.ticker, dates)
    else:
        raise SystemExit("Pass either --kaggle-csv <path> or --demo")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df)} headlines to {args.out}")


if __name__ == "__main__":
    main()
