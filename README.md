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

## Tests

```bash
ruff check .
pytest
```

## License

MIT: see `LICENSE`.
