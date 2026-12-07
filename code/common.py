"""Shared data loading and the regression of eq. (2)."""
import numpy as np
import pandas as pd

PANEL = "data/panel.csv.gz"
COUNTRIES = ["usa", "can", "gbr", "deu", "fra", "ita", "jpn", "aus"]
HEAD = ["US", "CA", "UK", "DE", "FR", "IT", "JP", "AU"]
INTL = COUNTRIES[1:]
YS = ["ret_ls", "long_contrib", "short_contrib", "diff"]  # anomaly return, long leg, short leg, difference


def load_panel(capm=False):
    """The panel with returns in percent, the leg difference, anomaly-country ids, integer months
    (year * 12 + month - 1) and a linear trend in years since January 1986. With capm=True, the returns
    are CAPM-adjusted first (see capm_adjust)."""
    p = pd.read_csv(PANEL)
    p["month"] = p["month"].str[:4].astype(int) * 12 + p["month"].str[5:7].astype(int) - 1
    if capm:
        p = capm_adjust(p)
    for v in ["ret_ls", "long_contrib", "short_contrib"]:
        p[v] = 100 * p[v]
    p["diff"] = p["long_contrib"] - p["short_contrib"]
    p["ic"] = p["country"] + "_" + p["factor"]
    p["trend"] = (p["month"] - 1986 * 12) / 12
    return p


def capm_adjust(p):
    """Return minus beta times the market return, with beta estimated per country, anomaly and weighting,
    separately in-sample and after the sample period."""
    p = p.copy()
    post = (p["period"] != "in_sample").astype(int)
    keys = [p["weighting"], p["country"], p["factor"], post]
    x = p["ret_mkt"] - p.groupby(keys)["ret_mkt"].transform("mean")
    for c in ["ret_ls", "long_contrib", "short_contrib"]:
        y = p[c] - p.groupby(keys)[c].transform("mean")
        beta = (x * y).groupby(keys).transform("sum") / (x * x).groupby(keys).transform("sum")
        p[c] = p[c] - beta * p["ret_mkt"]
    return p


def demean(d, cols, month_fe=False):
    """Remove anomaly-country fixed effects (and month fixed effects, by alternating projections)."""
    X = d[cols].astype(float).copy()
    gi, gm = d["ic"].to_numpy(), d["month"].to_numpy()
    for _ in range(500 if month_fe else 1):
        X0 = X
        X = X - X.groupby(gi).transform("mean")
        if not month_fe:
            break
        X = X - X.groupby(gm).transform("mean")
        if np.abs((X - X0).to_numpy()).max() < 1e-9:
            break
    return X


def reg(d, y, xs, month_fe=False, dof=False, vcov=False):
    """Eq. (2) by OLS with anomaly-country fixed effects and standard errors clustered by month.
    Returns the coefficients and t-statistics (or the covariance matrix with vcov=True).
    dof=True adds the (n - 1) / (n - k) small-sample factor, as used for Table 3."""
    X = demean(d, [y] + xs, month_fe)
    Y, Xm = X[y].to_numpy(), X[xs].to_numpy()
    xtx = np.linalg.inv(Xm.T @ Xm)
    b = xtx @ Xm.T @ Y
    u = Y - Xm @ b
    S = pd.DataFrame(Xm * u[:, None]).groupby(d["month"].to_numpy()).sum().to_numpy()
    G = S.shape[0]
    c = G / (G - 1)
    if dof:
        n, k = len(Y), len(xs) + d["ic"].nunique()
        c *= (n - 1) / (n - k)
    V = c * xtx @ S.T @ S @ xtx
    return (b, V) if vcov else (b, b / np.sqrt(np.diag(V)))

