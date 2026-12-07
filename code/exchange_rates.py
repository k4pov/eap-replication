"""Monthly exchange-rate returns, used to convert the non-US spreads to local currency.

Input (data/fx/): Federal Reserve H.10 rates, downloaded 5 November 2026. fred_cad/jpy/gbp/aud/eur.csv
are FRED series DEXCAUS, DEXJPUS, DEXUSUK, DEXUSAL and DEXUSEU; h10_dem/frf/itl_*.html are the H.10
historical pages (dat89 and dat96) for the German mark, French franc and Italian lira before 1999. Month-end rate = last daily observation in the month, in USD per unit
of local currency; legacy currencies are converted to euro units at the fixed 1999 conversion rates.
"""
import re
from pathlib import Path

import pandas as pd

RAW = Path("data/fx")
END = "2025-12"

# country: (currency, first month, quoted as USD per unit of local currency?)
FRED = {
    "can": ("cad", "1981-12", False),
    "jpn": ("jpy", "1985-12", False),
    "gbr": ("gbp", "1985-12", True),
    "aus": ("aud", "1985-12", True),
}
# country: (legacy currency, units per euro, fixed on 31 December 1998)
EURO = {"deu": ("dem", 1.95583), "fra": ("frf", 6.55957), "ita": ("itl", 1936.27)}
MONTHS = {m: i + 1 for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())}


def month_end(daily):
    """Last available daily observation in each month."""
    return daily.groupby(daily.index.to_period("M")).last()


def read_fred(currency):
    df = pd.read_csv(RAW / f"fred_{currency}.csv")
    values = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    return month_end(pd.Series(values.values, index=pd.to_datetime(df.iloc[:, 0])).dropna())


def read_h10(currency):
    """Month-end legacy rates (units per USD) from the two saved H.10 pages."""
    values = {}
    for years in ("1971_1989", "1990_1998"):
        html = (RAW / f"h10_{currency}_{years}.html").read_text(errors="replace")
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html).replace("&nbsp;", " "))
        for day, mon, yy, rate in re.findall(r"(\d{1,2})- ?([A-Z][a-z]{2})- ?(\d{2}) +([\d.]+|ND)", text):
            if rate != "ND":  # ND = no data that day
                values[pd.Timestamp(1900 + int(yy), MONTHS[mon], int(day))] = float(rate)
    return month_end(pd.Series(values).sort_index())


def fx_returns():
    """One row per country and month: country, month ('YYYY-MM'), usd_per_local, fx_ret."""
    rates = {}
    for country, (series, start, usd_per_unit) in FRED.items():
        r = read_fred(series).loc[start:END]
        rates[country] = r if usd_per_unit else 1 / r

    eur = read_fred("eur").loc["1999-01":END]
    for country, (code, per_euro) in EURO.items():
        legacy = per_euro / read_h10(code).loc["1985-12":"1998-12"]
        rates[country] = pd.concat([legacy, eur])

    parts = []
    for country, r in rates.items():
        full = pd.period_range(r.index[0], r.index[-1], freq="M")
        assert r.index.equals(full), f"missing months for {country}"
        parts.append(pd.DataFrame({"country": country, "month": r.index.astype(str),
                                   "usd_per_local": r.values, "fx_ret": r.pct_change().values}))
    return pd.concat(parts, ignore_index=True)

