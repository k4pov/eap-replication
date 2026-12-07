# Replication code: post-publication anomaly returns by long and short leg

Reproduces every result in the paper (Empirical Asset Pricing, Aarhus University, 2026) from the raw data in `data/`.

## Run

Requires [uv](https://docs.astral.sh/uv/). From this folder:

```
uv sync
uv run python code/build_panel.py   # builds data/panel.csv.gz (about 1 minute)
uv run python code/analysis.py      # saves all results to output/ (about 1 minute)
```

`uv sync` installs the Python version in `.python-version` and the package versions in `uv.lock`. `analysis.py` saves the numbers behind each table as csv files in `output/` and prints the numbers quoted in the text that are not in a table.

## Contents

| Path | Contents |
|---|---|
| `code/anomaly_dates.py` | Sample start, sample end and publication month of each anomaly |
| `code/exchange_rates.py` | Monthly exchange-rate returns (USD to local currency) |
| `code/build_panel.py` | Builds the anomaly panel from the raw data |
| `code/common.py` | Data loading and the regression of eq. (2) |
| `code/analysis.py` | Computes all results |
| `data/jkp/` | Jensen, Kelly and Pedersen (2023) global factor data, https://jkpfactors.com (downloaded 3 November 2026, data through December 2025; CC BY-NC 4.0). `portfolios_<country>_<weighting>.zip`: monthly tercile portfolio returns of all factors; `market_<country>_<weighting>.zip`: market returns; `ew` = equal weights, `vw` = value weights. `factor_details.xlsx`: factor names, citations, in-sample periods and directions |
| `data/fx/` | Exchange rates, downloaded 5 November 2026. `fred_<currency>.csv`: FRED series DEXCAUS, DEXJPUS, DEXUSUK, DEXUSAL and DEXUSEU (https://fred.stlouisfed.org). `h10_<currency>_<years>.html`: Federal Reserve H.10 historical rates for the German mark, French franc and Italian lira (https://www.federalreserve.gov/releases/h10/hist/, pages dat89 and dat96) |
| `data/publication_dates.csv` | Hand-collected publication year and month of each original paper, set by the rules in the appendix table of the paper (an empty month means January of the following year) |
| `data/predictor_types.csv` | Predictor type of each anomaly (McLean and Pontiff 2016: Event, Fundamental, Market, Valuation) |
