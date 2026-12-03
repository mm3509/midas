# Backtest

This repository contains the final code for my courses B8163 and B9156.

## Structure

```
src/midas/
├── data/            # getting data: WRDS (CRSP, Compustat), SEC EDGAR, Yahoo Finance
├── backtester.py    # the backtester
├── valuation/       # the DCF model
├── text/            # risk-factor extraction and textual similarity
└── strategies/      # trading strategies, including lazy_prices/
examples/            # one runnable script per lecture
tests/               # tests, including the doc-tests
```

## Installation

```bash
pip install -e ".[dev]"
```

## WRDS credentials

Copy `.env.example` to `.env` and write your WRDS username and password. Never commit `.env`: it is in `.gitignore`. WRDS data cannot be shared, so the cache of downloaded data is not in this repository either.

## Lazy Prices: two backtests, 2014-2025

The Lazy Prices strategy of [Cohen, Malloy, and Nguyen (2020)](https://www.nber.org/papers/w25084): companies that change the risk factors of their 10-K tend to have lower returns afterwards. Both backtests compare the risk factors of each 10-K with those of the company's 10-K one year earlier (average of the Jaccard and cosine similarities), rebalance at the end of each month, and hold equal-weighted long and short legs.

1. Download the 10-K filings from SEC EDGAR and extract their risk factors (several hours; can be stopped and restarted):

   ```bash
   python src/midas/data/edgar.py backwards
   python src/midas/text/risk_factors.py 10-K 2013 2025
   ```

2. Text mining only, with public data (the SEC's tickers and Yahoo Finance prices): long the top quintile of similarity, short the bottom quintile.

   ```bash
   python src/midas/strategies/lazy_prices/text_only.py        # quintiles
   python src/midas/strategies/lazy_prices/text_only.py 0.1    # deciles
   ```

3. Text mining and the DCF combined, without look-ahead or survivorship bias (needs a WRDS account, see below): every US common stock in CRSP, a point-in-time DCF from Compustat, and the quantile method to select 10 companies in each leg.

   ```bash
   python src/midas/strategies/lazy_prices/backtest_2014_2025.py 10
   ```

Results from February 2014 to December 2025:

| Monthly long-short | Annual return | St-dev | Sharpe ratio |
|---|---|---|---|
| Text mining only, quintiles | 5.1% | 5.0% | 1.03 |
| Text mining only, deciles | 8.7% | 7.9% | 1.10 |
| Text mining and DCF, 10 companies per leg | 25.0% | 24.1% | 1.05 |
| SP500 (^GSPC) | 12.2% | 17.5% | 0.75 |

The text-only backtest has survivorship bias (today's tickers), and its Yahoo prices include dividends; the combined backtest uses CRSP total returns; the SP500 excludes dividends.

## Tests

```bash
ruff check .
pytest
```

## License

MIT: see `LICENSE`.
