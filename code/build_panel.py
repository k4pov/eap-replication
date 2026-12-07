"""Build the anomaly panel: one row per country, weighting, anomaly and month.

Inputs: JKP tercile portfolio and market returns (data/jkp/), anomaly dates (anomaly_dates.py) and
exchange rates (exchange_rates.py). Output: data/panel.csv.gz.

Sample rules:
  - Eight countries; equal and value weights; January 1986 to December 2025.
  - Long leg = the tercile with the highest expected return in the original paper (JKP's direction).
  - At least 5 stocks in the long, middle and short tercile in a month.
  - At least 60 months per country-anomaly (JKP's rule), and at least 12 in-sample and 12
    post-publication months per country-anomaly.
  - Periods: in-sample up to the original sample end, post-sample until publication, then
    post-publication. Months before the original sample start are dropped.
  - Anomaly and leg returns of non-US countries are converted from USD to local currency.
"""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from anomaly_dates import factor_periods
from exchange_rates import fx_returns

RAW = Path("data/jkp")
OUT = Path("data/panel.csv.gz")
COUNTRIES = ["usa", "can", "deu", "fra", "ita", "jpn", "gbr", "aus"]
WEIGHTINGS = ["ew", "vw"]
SAMPLE_START = pd.Period("1986-01", freq="M")


def read_zip(path):
    with zipfile.ZipFile(path) as z:
        with z.open(z.namelist()[0]) as f:
            return pd.read_csv(f)


periods = factor_periods()[["factor", "direction", "sample_start", "sample_end", "publication"]]
fx = fx_returns()

rows = []
for country in COUNTRIES:
    for w in WEIGHTINGS:
        pf = read_zip(RAW / f"portfolios_{country}_{w}.zip")
        mkt = read_zip(RAW / f"market_{country}_{w}.zip")

        pf = pf.rename(columns={"name": "factor"})
        pf = pf[pf["factor"].isin(periods["factor"])]
        ret = pf.pivot_table(index=["factor", "date"], columns="pf", values="ret")
        n = pf.pivot_table(index=["factor", "date"], columns="pf", values="n")
        ret.columns = [f"pf{int(c)}" for c in ret.columns]
        n.columns = [f"n{int(c)}" for c in n.columns]
        d = ret.join(n).reset_index().merge(periods, on="factor", how="inner")

        # Long and short leg from the original paper's direction
        high = d["direction"] == 1
        d["ret_long"] = np.where(high, d["pf3"], d["pf1"])
        d["ret_short"] = np.where(high, d["pf1"], d["pf3"])
        d["n_long"] = np.where(high, d["n3"], d["n1"])
        d["n_short"] = np.where(high, d["n1"], d["n3"])
        d["n_mid"] = d["n2"]
        d = d[(d["n_long"] >= 5) & (d["n_short"] >= 5) & (d["n_mid"] >= 5)]

        # Anomaly return and the legs, relative to the middle tercile
        d["ret_ls"] = d["ret_long"] - d["ret_short"]
        d["long_contrib"] = d["ret_long"] - d["pf2"]
        d["short_contrib"] = d["pf2"] - d["ret_short"]
        # Local market return (JKP, same weighting), used for the CAPM alphas
        d = d.merge(mkt[["date", "ret"]].rename(columns={"ret": "ret_mkt"}), on="date", how="left")

        d["month"] = pd.PeriodIndex(pd.to_datetime(d["date"]), freq="M")
        d = d[(d["month"] >= d["sample_start"]) & (d["month"] >= SAMPLE_START)]
        d["period"] = np.select(
            [d["month"] <= d["sample_end"], d["month"] < d["publication"]],
            ["in_sample", "post_sample"], default="post_publication")
        d["country"] = country
        d["weighting"] = w

        # Local currency: a USD spread between two portfolios equals (1 + x) times the local spread,
        # where x is the monthly change in the USD value of the local currency
        if country != "usa":
            d["month_str"] = d["month"].astype(str)
            fxc = fx[fx["country"] == country].rename(columns={"month": "month_str"})
            d = d.merge(fxc[["month_str", "fx_ret"]], on="month_str", how="left")
            assert d["fx_ret"].notna().all(), f"missing exchange rate for {country}"
            for col in ["ret_ls", "long_contrib", "short_contrib"]:
                d[col] = d[col] / (1 + d["fx_ret"])
        rows.append(d)

panel = pd.concat(rows, ignore_index=True)
keys = [panel[k] for k in ["country", "weighting", "factor"]]
panel = panel[panel.groupby(keys)["month"].transform("size") >= 60]
keys = [panel[k] for k in ["country", "weighting", "factor"]]
n_in = (panel["period"] == "in_sample").groupby(keys).transform("sum")
n_pp = (panel["period"] == "post_publication").groupby(keys).transform("sum")
panel = panel[(n_in >= 12) & (n_pp >= 12)]

panel["post_sample"] = (panel["period"] == "post_sample").astype(int)
panel["post_publication"] = (panel["period"] == "post_publication").astype(int)
cols = ["country", "weighting", "factor", "month", "period", "post_sample", "post_publication",
        "ret_ls", "long_contrib", "short_contrib", "ret_mkt", "n_long", "n_mid", "n_short"]
panel = panel[cols].sort_values(["country", "weighting", "factor", "month"])
panel.to_csv(OUT, index=False)
print(f"Wrote {OUT} ({len(panel):,} rows)")
