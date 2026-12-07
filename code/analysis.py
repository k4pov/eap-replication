"""Compute every result in the paper and save it to output/ as csv (equal weights unless stated).

  output/factor_periods.csv  sample start, sample end and publication month of each anomaly (Appendix)
  output/sample.csv          anomalies, stocks per tercile and months per anomaly by country (Table 1)
  output/returns.csv         mean returns by country, leg and period (Appendix)
  output/results.csv         post-sample and post-publication coefficients, eq. (2) (Table 3)
  output/categories.csv      post-publication coefficients by predictor type, also with month fixed
                             effects (Table 4 and Appendix)
  output/robustness.csv      post-publication coefficients under each robustness specification (Table 5
                             and Appendix)

It also prints the numbers in the text that are not in a table: the share of anomalies with a negative
post-publication coefficient (Section 5.3) and the leg-slope test (Section 6).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from common import COUNTRIES, INTL, YS, load_panel, reg
from anomaly_dates import factor_periods

OUT = Path("output")
OUT.mkdir(exist_ok=True)
REGIONS = COUNTRIES + ["intl"]  # "intl" = the seven non-US countries pooled
XS = ["post_sample", "post_publication"]
PERIODS = ["in_sample", "post_sample", "post_publication"]


def sample(d, region):
    return d[d["country"].isin(INTL)] if region == "intl" else d[d["country"] == region]


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / name, index=False, float_format="%.6f")
    print("Wrote", OUT / name)


def mean_t(r, month):
    """Mean and t-statistic, standard errors clustered by month."""
    m = r.mean()
    s = (r - m).groupby(month).sum()
    g, n = len(s), len(r)
    return m, m / (np.sqrt((s**2).sum() * g / (g - 1)) / n)


p = load_panel()
ew = p[p["weighting"] == "ew"]
types = pd.read_csv("data/predictor_types.csv").set_index("factor")["category"]

# Anomaly periods
f = factor_periods().merge(types.rename("type").reset_index(), on="factor", how="left")
f[["factor", "name", "cite", "type", "sample_start", "sample_end", "publication"]].to_csv(
    OUT / "factor_periods.csv", index=False)
print("Wrote", OUT / "factor_periods.csv")

# Table 1: sample
rows = []
for c in COUNTRIES:
    d = ew[ew["country"] == c]
    per = d.groupby(["factor", "period"]).size().unstack(fill_value=0)
    rows.append({"country": c, "anomalies": d["factor"].nunique(),
                 "stocks_per_tercile": ((d["n_long"] + d["n_mid"] + d["n_short"]) / 3).mean(),
                 "months_all": per.sum(axis=1).mean(),
                 **{"months_" + k: per[k].mean() if k in per else 0 for k in PERIODS}})
save("sample.csv", rows)

# Appendix: mean returns by period
rows = []
for c in REGIONS:
    for y in YS[:3]:
        for k in PERIODS:
            d = sample(ew, c)
            d = d[d["period"] == k]
            m, t = mean_t(d[y], d["month"])
            rows.append({"country": c, "y": y, "period": k, "mean": m, "t": t})
save("returns.csv", rows)

# Table 3: eq. (2) by country (with the small-sample factor, see common.reg)
rows = []
for c in REGIONS:
    for y in YS:
        b, t = reg(sample(ew, c), y, XS, dof=True)
        rows.append({"country": c, "y": y, "b_ps": b[0], "t_ps": t[0], "b_pp": b[1], "t_pp": t[1]})
save("results.csv", rows)

# Table 4 and Appendix: by predictor type, without and with month fixed effects
rows = []
d0 = ew.assign(type=ew["factor"].map(types))
for month_fe in [False, True]:
    for c in ["usa", "intl"]:
        for typ in ["Event", "Fundamental", "Market", "Valuation"]:
            d = sample(d0, c)
            d = d[d["type"] == typ]
            for y in YS:
                b, t = reg(d, y, XS, month_fe=month_fe)
                rows.append({"month_fe": month_fe, "country": c, "type": typ, "n": d["factor"].nunique(),
                             "y": y, "b_pp": b[1], "t_pp": t[1]})
save("categories.csv", rows)

# Table 5 and Appendix: robustness
SPECS = {"main": ("ew", {}), "trend": ("ew", {"trend": True}), "month_fe": ("ew", {"month_fe": True}),
         "capm": ("ew", {"capm": True}), "value_weights": ("vw", {})}
pc = load_panel(capm=True)
rows = []
for spec, (w, s) in SPECS.items():
    d0 = pc if s.get("capm") else p
    d0 = d0[d0["weighting"] == w]
    xs = XS + (["trend"] if s.get("trend") else [])
    for c in REGIONS:
        for y in YS:
            b, t = reg(sample(d0, c), y, xs, month_fe=s.get("month_fe", False))
            rows.append({"spec": spec, "country": c, "y": y, "b_pp": b[1], "t_pp": t[1]})
save("robustness.csv", rows)

# Section 5.3: eq. (2) anomaly by anomaly, share with a negative post-publication coefficient
print("\nShare of anomalies with a negative post-publication coefficient (Section 5.3)")
for region, cs in [("US", ["usa"]), ("Non-US (pooled)", INTL)]:
    d0 = ew[ew["country"].isin(cs)]
    for y, leg in [("long_contrib", "long leg"), ("short_contrib", "short leg")]:
        b = np.array([reg(d, y, XS)[0][1] for _, d in d0.groupby("factor")])
        print(f"   {region}, {leg}: {100 * (b < 0).mean():.2f}% of {len(b)} anomalies")
