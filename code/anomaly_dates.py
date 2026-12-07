"""Sample start, sample end and publication month of each JKP factor.

Inputs: data/jkp/factor_details.xlsx (JKP's factor details: abbreviation, name, citation, in-sample
years, direction) and data/publication_dates.csv (hand-collected publication year and month of each
original paper: the cover date of the printed issue; if the paper has no month, January of the
following year). Factors without a citation, or citing a book, are dropped (140 factors remain).
"""

from pathlib import Path

import pandas as pd

DETAILS = Path("data/jkp/factor_details.xlsx")
PUB_DATES = Path("data/publication_dates.csv")

# Misspelled citations in JKP's file (ret_3_1 and ret_9_1 cite "Jegedeesh")
CITE_TYPOS = {"Jegedeesh and Titman (1993)": "Jegadeesh and Titman (1993)"}

# Citations shown in the factor table, written as in JKP's Global Factor Data Documentation (Section 10,
# Table 9) where factor_details.xlsx uses a working-paper year or a misspelled name. Applied after the
# merge with publication_dates.csv, which uses the factor_details.xlsx spelling. Display only.
CITE_DOC = {
    "Belo and Lin (2011)": "Belo and Lin (2012)",
    "Bouchard, Krüger, Landier and Thesmar (2019)": "Bouchaud, Krueger, Landier and Thesmar (2019)",
    "Stambaugh and Yuan (2016)": "Stambaugh and Yuan (2017)",
    "Assness, Frazzini and Pedersen (2018)": "Asness, Frazzini and Pedersen (2019)",
    "Assness, Frazzini, Gormsen, Pedersen (2020)": "Asness, Frazzini, Gormsen and Pedersen (2020)",
}


def factor_periods():
    """One row per factor used in the analysis (140), with monthly Periods."""
    fd = pd.read_excel(DETAILS, sheet_name="details")
    fd = fd[fd["abr_jkp"].notna() & fd["cite"].notna()]
    years = fd["in-sample period"].str.extract(r"(\d{4})\D+(\d{4})").astype(int)

    pub = pd.read_csv(PUB_DATES)
    pub = pub[pub["journal"] != "BOOK"]
    no_month = pub["pub_month"].isna()
    pub["publication"] = pd.PeriodIndex.from_fields(
        year=pub["pub_year"] + no_month, month=pub["pub_month"].fillna(1).astype(int), freq="M")

    out = pd.DataFrame({
        "factor": fd["abr_jkp"].values,
        "name": fd["name_new"].values,
        "cite": fd["cite"].str.strip().replace(CITE_TYPOS).values,
        "direction": fd["direction"].astype(int).values,
        "sample_start": pd.PeriodIndex.from_fields(year=years[0], month=[1] * len(fd), freq="M"),
        "sample_end": pd.PeriodIndex.from_fields(year=years[1], month=[12] * len(fd), freq="M"),
    })
    out = out.merge(pub[["cite", "journal", "publication"]], on="cite", how="inner")
    out["cite"] = out["cite"].replace(CITE_DOC)

    # The sample end must lie before publication (only div12m_me is moved)
    out["jkp_sample_end"] = out["sample_end"]
    late = out["sample_end"] >= out["publication"]
    out["sample_end_adjusted"] = late
    out.loc[late, "sample_end"] = pd.PeriodIndex.from_fields(
        year=out.loc[late, "publication"].dt.year - 1, month=[12] * late.sum(), freq="M")
    return out.sort_values("factor").reset_index(drop=True)

