# Stock Price vs. News Sentiment Analysis

Does news sentiment about a stock actually relate to (or predict) how its price
moves? This project builds an end-to-end pipeline to find out: pull historical
price data, score news headline sentiment, merge the two on date, and test
both same-day correlation and a naive "trade on yesterday's sentiment" backtest
against buy-and-hold.

## Pipeline

```
fetch_prices.py   -> historical OHLCV via yfinance (any ticker; NSE tickers use .NS)
fetch_news.py     -> loads a Kaggle news-headline dataset (date, headline)
sentiment.py      -> scores each headline in [-1, 1] (lexicon-based, or swap in VADER)
analyze.py        -> merges price + daily sentiment, computes correlations, runs a toy backtest
visualize.py      -> price-vs-sentiment overlay chart + strategy-vs-buy&hold chart
main.py           -> orchestrates all of the above
```

## Quickstart

```bash
pip install -r requirements.txt

# 1. Get price data
python src/fetch_prices.py --ticker AAPL --start 2022-01-01 --end 2024-01-01

# 2. Get news data — download a Kaggle dataset (see below) and point at the CSV
python src/fetch_news.py --kaggle-csv path/to/kaggle_news.csv --out data/news.csv

# 3. Run everything (merge, correlate, backtest, chart)
python main.py --ticker AAPL --start 2022-01-01 --end 2024-01-01 --news-csv data/news.csv
```

No news dataset yet, or just want to see it work? Run the built-in demo —
it generates synthetic (but internally consistent) price and headline data so
the whole pipeline runs with zero setup:

```bash
python main.py --demo --ticker AAPL --start 2023-01-01 --end 2024-01-01
```

## Data sources

- **Prices**: [yfinance](https://pypi.org/project/yfinance/) — free, no API key,
  works for US tickers (`AAPL`) and NSE-listed Indian stocks (`RELIANCE.NS`, `TCS.NS`).
- **News**: a Kaggle financial-news dataset (e.g. *"Massive Stock News Analysis DB
  for NLP Backtest"*) — chosen over NewsAPI's free tier because it gives years of
  history instead of ~1 month, which matters for a real correlation/backtest study.
- **Stretch goal**: Reddit (r/wallstreetbets, r/stocks) via `PRAW`, for retail
  sentiment as a second, more volatile signal to compare against mainstream news.

## Method

1. **Sentiment scoring**: each headline gets a score in `[-1, 1]` from a small
   finance-flavored positive/negative word list (`src/sentiment.py`). This has
   no external dependencies or downloads, so the pipeline runs anywhere. A
   `vader_score()` function is included as a drop-in swap for a more robust,
   general-purpose sentiment model (`pip install nltk`, one-time
   `nltk.downloader vader_lexicon`).
2. **Daily aggregation**: headlines are grouped by date into an average daily
   sentiment score and a headline count (more headlines = more news attention
   that day, useful as a secondary signal).
3. **Correlation**: same-day `sentiment vs. return`, and a 1-day-lagged
   `sentiment[t] vs. return[t+1]` to check whether sentiment *leads* price
   rather than just moving with it.
4. **Toy backtest**: go long when sentiment clears a positive threshold, flat
   (or short) when it clears a negative threshold, hold for the next trading
   day, and compare cumulative return to plain buy-and-hold. This is a
   teaching/demo backtest, not a production trading strategy — it ignores
   transaction costs, slippage, and the harder lookahead-bias issues a real
   strategy has to guard against.

## Sample output (demo mode)

Running `python main.py --demo --ticker AAPL` produces:

- `outputs/price_vs_sentiment.png` — price overlaid with a 5-day rolling
  average sentiment line
- `outputs/strategy_vs_buyhold.png` — cumulative return of the sentiment
  strategy vs. buy-and-hold
- Console summary of same-day and lagged correlation coefficients

## Possible extensions

- Swap the lexicon scorer for a real financial NLP model (e.g. FinBERT) for
  materially better sentiment accuracy.
- Add the Reddit/PRAW retail-sentiment signal and compare it against
  mainstream news sentiment.
- Backtest across multiple tickers/sectors to see where the sentiment signal
  is strongest (large-cap tech vs. small-cap, etc.).
- Walk-forward validation instead of a single in-sample backtest window.

## Resume bullet (starting point — edit to match what you actually built/found)

> Built an end-to-end Python pipeline correlating stock price movement with
> news sentiment across N tickers; scored M headlines from a historical
> financial-news dataset, merged with yfinance price data, and backtested a
> sentiment-driven trading signal against buy-and-hold, finding a
> same-day correlation of X and a 1-day-lagged correlation of Y.

## Project structure

```
stock-sentiment-project/
├── main.py                  # orchestrator (has --demo mode, no setup required)
├── requirements.txt
├── src/
│   ├── fetch_prices.py
│   ├── fetch_news.py
│   ├── sentiment.py
│   ├── analyze.py
│   └── visualize.py
├── data/                    # CSVs land here
└── outputs/                 # charts land here
```
