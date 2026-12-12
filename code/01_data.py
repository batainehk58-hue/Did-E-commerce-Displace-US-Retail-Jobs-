"""01_data.py - Build the quarterly analysis dataset, 2000Q1-2026Q3, from the raw source files.

Raw files (./data/raw), all retrieved on 8 December 2026:
  bls_emp.json, bls_hrs.json, bls_eci.json  BLS Public Data API v2 (CES, CPS, CPI, ECI series; IDs below)
  tsadjustedsales.xlsx                      Census Quarterly Retail E-Commerce report, "Adjusted Sales Time
                                            Series" (release of 19 November 2026): total and e-commerce retail
                                            sales, $ million, seasonally adjusted
  supptsnotadjustedsales.xlsx               Census supplemental table 3 (not adjusted, 2018Q1-): e-commerce
                                            sales by kind of business, including nonstore retailers
  bea_nipa_extract.csv                      BEA NIPA quarterly flat file (NipaDataQ.txt): A191RX real GDP,
                                            A353RX real GDP goods, A067RX real disposable income,
                                            DGDSRG PCE goods price index

Monthly series are averaged to quarters over the months available. October 2025 CPI and CPS (unemployment)
data were not collected during the 2025 lapse in appropriations (BLS footnote codes X and 9), so the 2025Q4
CPI and UNR averages cover November-December only. The baseline sample ends in 2025Q3 for this reason.
Output: data/quarterly.csv
"""
import os, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")
OUT = os.path.join(HERE, "..", "data")

CES = {  # name: (series id, description)
    "RET": ("CES4200000001", "Retail trade, all employees (thous.)"),
    "WAR": ("CES4349300001", "Warehousing and storage, all employees (thous.)"),
    "COU": ("CES4349200001", "Couriers and messengers, all employees (thous.)"),
    "R441": ("CES4244100001", "Motor vehicle and parts dealers"),
    "R444": ("CES4244400001", "Building material and garden equipment and supplies dealers"),
    "R445": ("CES4244500001", "Food and beverage retailers"),
    "R449": ("CES4244900001", "Furniture, home furnishings, electronics, and appliance retailers"),
    "R455": ("CES4245500001", "General merchandise retailers"),
    "R456": ("CES4245600001", "Health and personal care retailers"),
    "R457": ("CES4245700001", "Gasoline stations and fuel dealers"),
    "R458": ("CES4245800001", "Clothing, clothing accessories, shoe, and jewelry retailers"),
    "R459": ("CES4245900001", "Sporting goods, hobby, musical instrument, book, and miscellaneous retailers"),
    "HLT": ("CES6562000001", "Health care, all employees (placebo)"),
    "PRO": ("CES6054000001", "Professional, scientific, and technical services (placebo)"),
    "WHL": ("CES4142000001", "Wholesale trade"),
    "MFG": ("CES3000000001", "Manufacturing"),
    "TNF": ("CES0000000001", "Total nonfarm"),
    "AHE_PNS": ("CES4200000008", "Retail AHE, production and nonsupervisory employees ($)"),
    "AHE_ALL": ("CES4200000003", "Retail AHE, all employees ($), from 2006M3"),
    "AWH_PNS": ("CES4200000007", "Retail average weekly hours, production and nonsupervisory"),
    "AWH_ALL": ("CES4200000002", "Retail average weekly hours, all employees, from 2006M3"),
    "PNS": ("CES4200000006", "Retail production and nonsupervisory employees (thous.)"),
    "HRS_PNS": ("CES4200000034", "Retail index of aggregate weekly hours, production and nonsupervisory (2002=100)"),
    "HRS_ALL": ("CES4200000016", "Retail index of aggregate weekly hours, all employees (2006=100), from 2006M3"),
    "AHE_PRIV_PNS": ("CES0500000008", "Total private AHE, production and nonsupervisory ($)"),
    "CPI": ("CUSR0000SA0", "CPI-U, all items, SA (1982-84=100)"),
    "UNR": ("LNS14000000", "Unemployment rate, SA (%)"),
}
ECI = {"ECI_RET": ("CIS2024120000000I", "ECI wages and salaries, private industry, retail trade, SA (Dec 2005=100)"),
       "ECI_PRIV": ("CIS2020000000000I", "ECI wages and salaries, private industry, SA (Dec 2005=100)")}
LOW = ["R441", "R445", "R456", "R457"]           # low online exposure (see Section 3.2)
HIGH = ["R449", "R455", "R458", "R459"]          # high online exposure; R444 treated separately


def load_bls():
    raw = {}
    for f in ("bls_emp.json", "bls_hrs.json", "bls_eci.json"):
        raw.update(json.load(open(os.path.join(RAW, f))))
    return raw


def bls_monthly(raw, sid):
    rows = []
    for d in raw[sid]:
        p = d["period"]
        if not (p.startswith("M") and p != "M13"):
            continue
        v = d["value"].strip()
        if v in ("-", ""):
            continue                              # not collected (2025 lapse in appropriations)
        rows.append((pd.Period(f"{d['year']}-{p[1:]}", "M"), float(v)))
    s = pd.Series(dict(rows)).sort_index()
    return s.groupby(s.index.asfreq("Q")).mean(), s.groupby(s.index.asfreq("Q")).size()


def bls_quarterly(raw, sid):
    rows = [(pd.Period(f"{d['year']}Q{int(d['period'][1:])}", "Q"), float(d["value"]))
            for d in raw[sid] if d["period"].startswith("Q") and d["period"] != "Q05"]
    return pd.Series(dict(rows)).sort_index()


def census_sales():
    d = pd.read_excel(os.path.join(RAW, "tsadjustedsales.xlsx"), header=None)
    out = {}
    for _, r in d.iterrows():
        lab = str(r[1])
        if "quarter" in lab and lab[0].isdigit():
            q = int(lab[0]); y = int(lab.split("quarter")[1].strip()[:4])
            out[pd.Period(f"{y}Q{q}", "Q")] = (float(r[2]), float(r[3]), float(r[4]))
    df = pd.DataFrame(out, index=["SALES_NOM", "ECSALES_NOM", "ECOM_PUB"]).T.sort_index()
    return df


SUPP_COLS = {  # column positions in Census supplemental Table 3 (header rows 3-4 of the sheet, verified)
    "SALES_NSA": 1, "EC_NSA": 2, "MV_SALES_NSA": 3, "MV_EC_NSA": 4, "FBE_SALES_NSA": 5, "FBE_EC_NSA": 6,
    "BLD_EC_NSA": 9, "CGM_SALES_NSA": 10, "CGM_EC_NSA": 11, "OTH_SALES_NSA": 14, "OTH_EC_NSA": 15,
    "NONSTORE_SALES_NSA": 20, "NONSTORE_EC_NSA": 21}


def census_nonstore():
    """Census supplemental Table 3 (not seasonally adjusted, $m, 2018Q1-; NAICS 2017 kind-of-business basis):
    total and e-commerce sales by kind of business, including nonstore retailers. 'S' (suppressed) -> NaN."""
    d = pd.read_excel(os.path.join(RAW, "supptsnotadjustedsales.xlsx"), header=None)
    hdr = [" ".join(str(x).split()) for x in d.iloc[3].tolist()]
    assert hdr[20].startswith("Nonstore") and hdr[3].startswith("Motor vehicle") and hdr[10].startswith("Clothing and general"), hdr
    out = {}
    for _, r in d.iterrows():
        lab = str(r[0])
        if "quarter" in lab and lab[0].isdigit():
            q = int(lab[0]); y = int(lab.split("quarter")[1].strip()[:4])
            out[pd.Period(f"{y}Q{q}", "Q")] = [pd.to_numeric(r[c], errors="coerce") for c in SUPP_COLS.values()]
    return pd.DataFrame(out, index=list(SUPP_COLS)).T.sort_index().astype(float)


def bea():
    d = pd.read_csv(os.path.join(RAW, "bea_nipa_extract.csv"))
    d["v"] = d["Value"].astype(str).str.replace(",", "").astype(float)
    d["q"] = pd.PeriodIndex(d["Period"], freq="Q")
    return d.pivot(index="q", columns="SeriesCode", values="v").rename(
        columns={"A191RX": "GDP", "A353RX": "GDP_GOODS", "A067RX": "DPI", "DGDSRG": "P_GOODS", "A067RC": "DPI_NOM"})


def build():
    raw = load_bls()
    cols, nmonths = {}, {}
    for k, (sid, _) in CES.items():
        cols[k], nmonths[k] = bls_monthly(raw, sid)
    for k, (sid, _) in ECI.items():
        cols[k] = bls_quarterly(raw, sid)
    df = pd.DataFrame(cols)
    df = df.join(census_sales(), how="left").join(bea(), how="left").join(census_nonstore(), how="left")
    df = df.loc["2000Q1":"2026Q3"].copy()
    df["MONTHS_CPI"] = nmonths["CPI"].reindex(df.index)
    df["MONTHS_UNR"] = nmonths["UNR"].reindex(df.index)

    # identities and constructed series
    df["NET"] = df["RET"] + df["WAR"]
    df["RET_LOW"] = df[LOW].sum(axis=1)
    df["RET_HIGH"] = df[HIGH].sum(axis=1)
    df["SUBSECTOR_SUM"] = df[LOW + HIGH + ["R444"]].sum(axis=1)
    df["ECOM"] = 100 * df["ECSALES_NOM"] / df["SALES_NOM"]                # unrounded share, %
    df["STORE_NOM"] = df["SALES_NOM"] - df["ECSALES_NOM"]
    base = pd.Period("2017Q1")                                          # deflator rebased to 2017 = 100
    pg = df["P_GOODS"] / df.loc[df.index.year == 2017, "P_GOODS"].mean()
    df["SALES_R"] = df["SALES_NOM"] / pg                                # $m of 2017
    df["EC_R"] = df["ECSALES_NOM"] / pg
    df["STORE_R"] = df["STORE_NOM"] / pg
    cpi17 = df.loc[df.index.year == 2017, "CPI"].mean()
    df["CPI17"] = 100 * df["CPI"] / cpi17
    df["ECI_RET_R"] = df["ECI_RET"] / df["CPI17"] * 100
    df["ECI_PRIV_R"] = df["ECI_PRIV"] / df["CPI17"] * 100
    df["AHE_PNS_R"] = df["AHE_PNS"] / df["CPI17"] * 100
    df["AHE_ALL_R"] = df["AHE_ALL"] / df["CPI17"] * 100
    df["AHE_PRIV_PNS_R"] = df["AHE_PRIV_PNS"] / df["CPI17"] * 100
    df["NONSTORE_EC_SHARE"] = 100 * df["NONSTORE_EC_NSA"] / df["EC_NSA"]  # share of e-commerce sold by nonstore retailers
    for v in ["RET", "WAR", "NET", "RET_LOW", "RET_HIGH", "R444", "COU", "HLT", "PRO", "WHL", "MFG", "TNF",
              "GDP", "GDP_GOODS", "DPI", "SALES_R", "EC_R", "STORE_R", "ECI_RET_R", "ECI_PRIV_R",
              "AHE_PNS_R", "AHE_ALL_R", "AHE_PRIV_PNS_R", "HRS_PNS", "HRS_ALL", "PNS"] + LOW + HIGH:
        df["ln" + v] = np.log(df[v])

    # dummies
    q = df.index
    df["I20Q2"] = (q == pd.Period("2020Q2")).astype(float)
    df["I20Q3"] = (q == pd.Period("2020Q3")).astype(float)
    df["I20Q4"] = (q == pd.Period("2020Q4")).astype(float)
    df["D_COVID"] = df[["I20Q2", "I20Q3", "I20Q4"]].sum(axis=1)
    df["D_REC"] = ((q >= pd.Period("2021Q1")) & (q <= pd.Period("2021Q4"))).astype(float)
    df["D_POST"] = (q >= pd.Period("2020Q2")).astype(float)
    df["D_AMZ"] = (q >= pd.Period("2018Q4")).astype(float)              # Amazon $15 floor, effective 1 Nov 2018
    df["D_GFC"] = ((q >= pd.Period("2008Q1")) & (q <= pd.Period("2009Q2"))).astype(float)  # NBER recession
    df.index = df.index.astype(str)
    df.index.name = "quarter"
    return df


if __name__ == "__main__":
    df = build()
    df.to_csv(os.path.join(OUT, "quarterly.csv"))
    meta = {k: v for k, v in {**CES, **ECI}.items()}
    json.dump(meta, open(os.path.join(OUT, "series_ids.json"), "w"), indent=1)
    chk = (df["SUBSECTOR_SUM"] - df["RET"]).abs().max()
    print("max |sum of nine subsectors - retail total| =", round(chk, 3))
    print("max |ECOM computed - published| =", round((df["ECOM"] - df["ECOM_PUB"]).abs().max(), 3))
    print(df.loc[["2000Q1", "2001Q1", "2016Q1", "2020Q1", "2020Q2", "2025Q3", "2025Q4", "2026Q3"],
                 ["RET", "WAR", "ECOM", "SALES_R", "EC_R", "STORE_R", "UNR", "ECI_RET_R", "AHE_PNS_R", "CPI", "MONTHS_CPI", "MONTHS_UNR"]].round(2).to_string())
