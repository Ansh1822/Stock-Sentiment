"""
sentiment.py
-------------
Scores headline sentiment.

Two backends:
  1. `lexicon_score()` - a small built-in finance-flavored word list. Zero
     dependencies, zero downloads, works anywhere. Good enough to prove out
     the pipeline and for offline/CI use.
  2. `vader_score()` - wraps nltk's VADER sentiment analyzer for a more
     robust general-purpose score. Requires `pip install nltk` and, once,
     `python -m nltk.downloader vader_lexicon`.

Swap which one `score_headlines()` uses via the `backend` argument.
"""
import re
import argparse
import pandas as pd

POSITIVE_WORDS = {
    "beat", "beats", "beating", "record", "upgrade", "upgraded", "surge",
    "surges", "jump", "jumps", "growth", "strong", "gain", "gains", "rally",
    "profit", "profits", "buy", "outperform", "partnership", "deal",
    "expands", "expansion", "innovative", "breakthrough", "soar", "soars",
    "boost", "boosts", "positive", "optimistic", "bullish", "success",
}
NEGATIVE_WORDS = {
    "miss", "misses", "missed", "downgrade", "downgraded", "slide",
    "slides", "slump", "fall", "falls", "falling", "drop", "drops",
    "loss", "losses", "layoff", "layoffs", "recall", "recalls", "lawsuit",
    "investigation", "scrutiny", "sell", "underperform", "cut", "cuts",
    "weak", "decline", "declines", "bearish", "concern", "concerns",
    "fraud", "scandal", "plunge", "plunges",
}

_word_re = re.compile(r"[a-zA-Z']+")


def lexicon_score(text: str) -> float:
    """Return a score in [-1, 1]: (positive_hits - negative_hits) / total_hits."""
    words = {w.lower() for w in _word_re.findall(text)}
    pos = len(words & POSITIVE_WORDS)
    neg = len(words & NEGATIVE_WORDS)
    total = pos + neg
    if total == 0:
        return 0.0
    return (pos - neg) / total


def vader_score(text: str) -> float:
    """Compound sentiment score in [-1, 1] using nltk's VADER."""
    from nltk.sentiment import SentimentIntensityAnalyzer  # lazy import
    if not hasattr(vader_score, "_sia"):
        vader_score._sia = SentimentIntensityAnalyzer()
    return vader_score._sia.polarity_scores(text)["compound"]


def score_headlines(df: pd.DataFrame, backend: str = "lexicon",
                     headline_col: str = "headline") -> pd.DataFrame:
    """Add a `sentiment` column (per-headline score in [-1, 1])."""
    scorer = {"lexicon": lexicon_score, "vader": vader_score}[backend]
    out = df.copy()
    out["sentiment"] = out[headline_col].apply(scorer)
    return out


def daily_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-headline scores into one avg sentiment + headline count per day."""
    daily = (
        df.groupby("date")["sentiment"]
        .agg(avg_sentiment="mean", headline_count="count")
        .reset_index()
    )
    return daily


def main():
    parser = argparse.ArgumentParser(description="Score headline sentiment")
    parser.add_argument("--in", dest="in_path", default="data/news.csv")
    parser.add_argument("--out", default="data/news_scored.csv")
    parser.add_argument("--backend", choices=["lexicon", "vader"], default="lexicon")
    args = parser.parse_args()

    df = pd.read_csv(args.in_path, parse_dates=["date"])
    scored = score_headlines(df, backend=args.backend)
    scored.to_csv(args.out, index=False)
    print(f"Scored {len(scored)} headlines -> {args.out}")


if __name__ == "__main__":
    main()
