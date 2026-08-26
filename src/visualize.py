"""
visualize.py
-------------
Builds the charts that make this project demo-able: price vs sentiment
overlay, and strategy vs buy-and-hold cumulative returns.
"""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_price_and_sentiment(df: pd.DataFrame, ticker: str, out_path: str):
    fig, ax1 = plt.subplots(figsize=(11, 5))

    ax1.plot(df["date"], df["close"], color="#1f77b4", linewidth=1.5, label="Close price")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Close price", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")

    ax2 = ax1.twinx()
    ax2.plot(df["date"], df["avg_sentiment"].rolling(5).mean(), color="#d62728",
              linewidth=1.2, alpha=0.8, label="Sentiment (5d avg)")
    ax2.axhline(0, color="gray", linestyle="--", linewidth=0.6)
    ax2.set_ylabel("Avg. news sentiment", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")

    plt.title(f"{ticker}: Price vs. News Sentiment")
    fig.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_backtest(df: pd.DataFrame, ticker: str, out_path: str):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(df["date"], df["strategy_cum_return"] * 100, label="Sentiment strategy", linewidth=1.6)
    ax.plot(df["date"], df["buy_hold_cum_return"] * 100, label="Buy & hold", linewidth=1.6, linestyle="--")
    ax.set_ylabel("Cumulative return (%)")
    ax.set_xlabel("Date")
    ax.axhline(0, color="gray", linewidth=0.6)
    ax.set_title(f"{ticker}: Sentiment Strategy vs. Buy & Hold (toy backtest)")
    ax.legend()
    fig.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate charts from merged data")
    parser.add_argument("--merged", required=True)
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--outdir", default="outputs")
    args = parser.parse_args()

    df = pd.read_csv(args.merged, parse_dates=["date"])
    plot_price_and_sentiment(df, args.ticker, f"{args.outdir}/price_vs_sentiment.png")
    plot_backtest(df, args.ticker, f"{args.outdir}/strategy_vs_buyhold.png")
    print(f"Saved charts to {args.outdir}/")


if __name__ == "__main__":
    main()
