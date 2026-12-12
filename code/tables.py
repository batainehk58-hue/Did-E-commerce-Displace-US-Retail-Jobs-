"""tables.py - builds every table of the revised paper and supplement from results/results.json.
Each function returns (title, header, rows, notes, panel_rows). Used by 04_manuscript.py."""
import math
import numpy as np
from statsmodels.tsa.adfvalues import mackinnoncrit
from docxkit import num, pv, pct, stars, MINUS

SAMPLE_LAB = {"FULL": "2001Q1–2025Q3", "PRE": "2001Q1–2019Q4"}
DEP_LAB = {"lnRET": "Retail, total", "lnRET_HIGH": "Retail, high exposure", "lnRET_LOW": "Retail, low exposure",
           "lnREL": "High relative to low", "lnWAR": "Warehousing", "lnNET": "Retail + warehousing",
           "lnHRS_PNS": "Retail aggregate hours (prod./nonsup.)", "lnCOU": "Couriers and messengers",
           "lnHLT": "Health care (placebo)", "lnPRO": "Professional and technical services (placebo)",
           "lnWHL": "Wholesale trade (placebo)"}
VAR_LAB = {"lnRET": "ln RET", "lnRET_HIGH": "ln HIGH", "lnRET_LOW": "ln LOW", "lnREL": "ln (HIGH/LOW)",
           "lnWAR": "ln WAR", "lnNET": "ln (RET + WAR)", "ECOM": "ECOM", "lnSALES_R": "ln real retail sales",
           "lnEC_R": "ln real e-commerce sales", "lnSTORE_R": "ln real store sales", "UNR": "UNR",
           "lnECI_RET_R": "ln real ECI, retail", "lnGDP_GOODS": "ln real GDP, goods", "lnHRS_PNS": "ln retail hours",
           "lnHLT": "ln health care", "lnPRO": "ln professional services", "lnWHL": "ln wholesale trade",
           "lnCOU": "ln couriers"}


def coef(b, se=None, p=None, d=4, scale=1.0):
    s = num(scale * b, d) + (stars(p) if p is not None else "")
    if se is not None:
        s += f" ({num(scale * se, d)})"
    return s


def ci(lo, hi, d=4, scale=1.0):
    return f"[{num(scale * lo, d)}, {num(scale * hi, d)}]"


def pfmt(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


# ------------------------------------------------------------------ Table I
def table_descriptives(R):
    t = R["table1"]
    rows_def = [("RET", "Retail trade employment (thous.)", "CES4200000001", 1),
                ("RET_HIGH", "High-exposure retail subsectors, HIGH (thous.)", "CES 449+455+458+459", 1),
                ("RET_LOW", "Low-exposure retail subsectors, LOW (thous.)", "CES 441+445+456+457", 1),
                ("R444", "Building material and garden (444) (thous.)", "CES4244400001", 1),
                ("WAR", "Warehousing and storage employment, WAR (thous.)", "CES4349300001", 1),
                ("NET", "RET + WAR (thous.)", "Constructed", 1),
                ("ECOM", "E-commerce share of retail sales, ECOM (%)", "Census QRECS, SA", 2),
                ("SALES_R", "Real retail sales ($bn of 2017, quarterly)", "Census / BEA", 1),
                ("EC_R", "Real e-commerce sales ($bn of 2017)", "Census / BEA", 1),
                ("STORE_R", "Real non-e-commerce sales ($bn of 2017)", "Census / BEA", 1),
                ("UNR", "Unemployment rate, UNR (%)", "LNS14000000", 2),
                ("ECI_RET_R", "Real ECI wages and salaries, retail (2017 = 100)", "CIS2024120000000I / CPI", 1),
                ("AHE_PNS_R", "Real AHE, retail prod./nonsup. (2017 $)", "CES4200000008 / CPI", 2),
                ("HRS_PNS", "Retail aggregate weekly hours index (2002 = 100)", "CES4200000034", 1),
                ("GDP_GOODS", "Real GDP, goods ($bn of 2017, SAAR)", "BEA A353RX", 0)]
    rows = []
    for k, lab, src, d in rows_def:
        v = list(t[k])
        if k in ("SALES_R", "EC_R", "STORE_R", "GDP_GOODS"):
            v = [x / 1000 for x in v]
        ms = lambda m, s: f"{num(m, d)} ({num(s, d)})"
        rows.append([lab, src, ms(v[0], v[1]), ms(v[2], v[3]), ms(v[4], v[5]), num(v[6], d), num(v[7], d)])
    header = ["Variable", "Source / series", "2001Q1–2025Q3", "2001Q1–2019Q4", "2020Q1–2025Q3", "2001Q1", "2025Q3"]
    notes = ("Mean (standard deviation) of quarterly averages of seasonally adjusted monthly data; n = 99, 76 and 23. "
             "HIGH: furniture, home furnishings, electronics and appliances (449), general merchandise (455), clothing, "
             "accessories, shoes and jewellery (458) and sporting goods, hobby, musical instrument, book and miscellaneous "
             "retailers (459). LOW: motor vehicles and parts (441), food and beverages (445), health and personal care (456) "
             "and gasoline stations and fuel dealers (457). The nine NAICS 2022 subsectors sum exactly to retail trade. "
             "Real sales are deflated by the PCE price index for goods; wages by the CPI-U; both rebased to 2017 = 100. "
             "QRECS = Quarterly Retail E-Commerce Sales.")
    src = ("Authors' own work using BLS Current Employment Statistics, Current Population Survey, CPI and Employment "
           "Cost Index; U.S. Census Bureau Quarterly Retail E-Commerce Sales; BEA National Income and Product Accounts")
    return "Table I. Variables, sources and descriptive statistics", header, rows, notes, (), src


# ------------------------------------------------------------------ Table II recessions
def table_recessions(R):
    S = R["stylised"]
    rows = []
    for v, lab in [("RET", "Retail, total"), ("RET_HIGH", "Retail, high exposure"), ("RET_LOW", "Retail, low exposure"),
                   ("WAR", "Warehousing")]:
        row = [lab]
        for ep in ("GFC", "COVID"):
            e = S[ep][v]
            if e["fall_pct"] >= 0:
                row += ["No decline", "–", "Never below reference"]
            else:
                row += [num(e["fall_pct"], 1), e["trough_q"],
                        (f"{e['recovered_q']} ({e['quarters_to_recover']})" if e["recovered_q"] else "Not recovered by 2025Q3")]
        rows.append(row)
    g, c = S["GFC"]["RET"], S["COVID"]["RET"]
    rows.append(["ECOM change, reference to trough (points)", num(g["dECOM_peak_trough"], 2), "", "", num(c["dECOM_peak_trough"], 2), "", ""])
    rows.append(["ECOM change, reference to retail recovery (points)", num(g["dECOM_peak_recovery"], 2), "", "",
                 num(c["dECOM_peak_recovery"], 2), "", ""])
    rows.append(["UNR change, reference to trough (points)", num(g["dUNR_peak_trough"], 2), "", "", num(c["dUNR_peak_trough"], 2), "", ""])
    header = ["", "2007–09: fall (%)", "Trough", "Back at reference level (quarters)", "2020: fall (%)", "Trough",
              "Back at reference level (quarters)"]
    notes = ("Reference quarters are those of the NBER business-cycle peaks: 2007Q4 (peak December 2007) and 2019Q4 "
             "(last full quarter before the February 2020 peak). Troughs are the lowest quarter within 2008Q1–2011Q4 and "
             "2020Q1–2020Q4. Recovery is the first quarter after the trough in which employment is at or above its "
             "reference-quarter level; quarters counted from the reference quarter. ECOM and UNR changes are measured "
             "over the same intervals for total retail employment.")
    return "Table II. Retail and warehousing employment in the 2007–09 and 2020 recessions", header, rows, notes, (), None


# ------------------------------------------------------------------ Table III unit roots
def ur_stars(stat, cvs):          # cvs = (1%, 5%, 10%) left tail
    return "***" if stat < cvs[0] else ("**" if stat < cvs[1] else ("*" if stat < cvs[2] else ""))


def kpss_stars(stat):
    return "***" if stat > 0.739 else ("**" if stat > 0.463 else ("*" if stat > 0.347 else ""))


ZA_CV = (-5.57, -5.08, -4.82)


def ur_rows(R, sname, vars_):
    t = R["table2"][sname]
    n = 99 if sname == "FULL" else 76
    cc, ct = mackinnoncrit(1, "c", n), mackinnoncrit(1, "ct", n)
    cd = mackinnoncrit(1, "c", n - 1)
    rows = []
    for v in vars_:
        r = t[v]
        lev_stat = (r["adf_c"] < cc[1] or r["pp_c"] < cc[1]) and r["kpss_c"] < 0.463
        diff_stat = r["adf_d"] < cd[1] and r["pp_d"] < cd[1]
        order = "I(0)" if lev_stat else ("I(1)" if diff_stat else "I(1)/I(2)")
        if not lev_stat and (r["adf_c"] < cc[1] or r["pp_c"] < cc[1] or r["kpss_c"] < 0.463 or r["adf_ct"] < ct[1]):
            order = "I(0)/I(1)"
        if not diff_stat:
            order += "†"
        rows.append([VAR_LAB.get(v, v),
                     num(r["adf_c"], 2) + ur_stars(r["adf_c"], cc), num(r["adf_ct"], 2) + ur_stars(r["adf_ct"], ct),
                     num(r["pp_c"], 2) + ur_stars(r["pp_c"], cc), num(r["kpss_c"], 3) + kpss_stars(r["kpss_c"]),
                     num(r["adf_d"], 2) + ur_stars(r["adf_d"], cd), num(r["pp_d"], 2) + ur_stars(r["pp_d"], cd),
                     num(r["kpss_d"], 3) + kpss_stars(r["kpss_d"]),
                     f"{num(r['za'], 2)}{ur_stars(r['za'], ZA_CV)} ({r['za_break']})", order])
    return rows, cc, ct


UR_MAIN = ["lnRET", "lnRET_HIGH", "lnRET_LOW", "lnREL", "lnWAR", "lnNET", "ECOM", "lnSALES_R", "lnEC_R", "lnSTORE_R",
           "UNR", "lnECI_RET_R", "lnGDP_GOODS"]
UR_HDR = ["Variable", "ADF c", "ADF c+t", "PP c", "KPSS c", "ADF Δ", "PP Δ", "KPSS Δ", "Zivot–Andrews C (break)", "Order"]


def ur_notes(cc, ct, n):
    return (f"ADF (lags 0–4 by AIC) and Phillips–Perron: H0 unit root; MacKinnon (2010) 5% critical values for T = {n}: "
            f"{num(cc[1], 2)} (constant) and {num(ct[1], 2)} (constant and trend). KPSS (Bartlett kernel, "
            "⌊4(T/100)^(2/9)⌋ lags): H0 stationarity; critical values 0.347/0.463/0.739 (10/5/1%). Zivot–Andrews Model C "
            "(15% trimming): critical values −4.82/−5.08/−5.57; break date = first quarter of the new regime. "
            "***/**/*: rejection at 1/5/10%. Order: I(0) if ADF or PP rejects at 5% in levels and KPSS does not; I(1) if "
            "neither level test rejects, KPSS rejects and both difference tests reject; I(0)/I(1) if the level tests "
            "conflict; I(1)/I(2) if no level test rejects and at least one difference test does not. † unit root in first "
            "differences not rejected by both ADF and PP at 5%.")


def table_unitroots(R):
    rows, cc, ct = ur_rows(R, "FULL", UR_MAIN)
    return ("Table III. Unit-root and stationarity tests, 2001Q1–2025Q3", UR_HDR, rows, ur_notes(cc, ct, 99), (), None)


# ------------------------------------------------------------------ Table IV ARDL retail
def ardl_cols(R, sname):
    t3 = R["table3"][sname]; rel = R["relative"][sname]
    return [("lnRET", t3["lnRET"]), ("lnRET_HIGH", t3["lnRET_HIGH"]), ("lnRET_LOW", t3["lnRET_LOW"]), ("lnREL", rel)]


def stable(o):
    cus = "Stable" if o["cusum_max_ratio"] <= 1 else "Unstable"
    csq = "Stable" if o["cusumsq_maxdev"] <= o["cusumsq_cv"] else "Unstable"
    return f"{cus} / {csq}"


def ardl_panel(R, sname):
    cols = ardl_cols(R, sname)
    rows = []
    rows.append(["ARDL order (p, q…)"] + ["(" + ", ".join(str(x) for x in o["order"]) + ")" for _, o in cols])
    rows.append(["F-statistic [p, I(1) regressors]"] + [f"{num(o['F'], 2)} [{pfmt(o['I1']['pF'])}]" for _, o in cols])
    rows.append(["   Simulated 5% bounds I(0) / I(1)"] + [f"{num(o['I0']['F_cv5'], 2)} / {num(o['I1']['F_cv5'], 2)}" for _, o in cols])
    rows.append(["t-statistic [p, I(1) regressors]"] + [f"{num(o['t'], 2)} [{pfmt(o['I1']['pt'])}]" for _, o in cols])
    rows.append(["   Simulated 5% bounds I(0) / I(1)"] + [f"{num(o['I0']['t_cv5'], 2)} / {num(o['I1']['t_cv5'], 2)}" for _, o in cols])
    rows.append(["Decision (F and t)"] + [{"No": "No level relation", "Coint.": "Level relation", "Incon.": "Inconclusive"}[o["verdict"]] for _, o in cols])
    rows.append(["Long-run ECOM coefficient (×100)"] + [coef(o["theta"][0], o["se_hac"][0], o["p_hac"][0], 2, 100) for _, o in cols])
    rows.append(["   95% HAC interval (×100)"] + [ci(*o["ci_hac"], 2, 100) for _, o in cols])
    rows.append(["   Bootstrap 95% interval (×100)"] + [ci(*o["boot_ci"][0], 2, 100) for _, o in cols])
    names = {"lnSALES_R": "ln real retail sales", "UNR": "UNR (×100)", "lnECI_RET_R": "ln real ECI, retail"}
    for nm, lab in names.items():
        r = [lab]
        for _, o in cols:
            if nm in o["names"]:
                j = o["names"].index(nm); sc = 100 if nm == "UNR" else 1
                r.append(coef(o["theta"][j], o["se_hac"][j], o["p_hac"][j], 2 if sc == 100 else 3, sc))
            else:
                r.append("–")
        rows.append(r)
    rows.append(["Adjustment coefficient φ"] + [num(o["phi"], 3) for _, o in cols])
    rows.append(["Breusch–Godfrey LM(4), p"] + [pfmt(o["diag"]["BG4"]) for _, o in cols])
    rows.append(["RESET quadratic / cubic, p"] + [f"{pfmt(o['diag']['RESET2'])} / {pfmt(o['diag']['RESET3'])}" for _, o in cols])
    rows.append(["Jarque–Bera, p"] + [pfmt(o["diag"]["JB"]) for _, o in cols])
    rows.append(["CUSUM / CUSUMSQ (5%)"] + [stable(o) for _, o in cols])
    rows.append(["n"] + [str(o["n"]) for _, o in cols])
    return rows


def table_ardl(R):
    rows = [["Panel A. 2001Q1–2025Q3 (impulse dummies 2020Q2, 2020Q3, 2020Q4 and recovery dummy 2021)"]]
    pa = ardl_panel(R, "FULL")
    rows += pa
    rows += [["Panel B. 2001Q1–2019Q4 (no dummies)"]]
    rows += ardl_panel(R, "PRE")
    panel_rows = (0, 1 + len(pa))
    header = ["", "ln RET", "ln HIGH", "ln LOW", "ln (HIGH/LOW)"]
    notes = ("Conditional ECM (Case III) with lags selected by BIC (maximum 4) on a common sample. Regressors: ECOM, ln real "
             "retail sales, UNR and ln real ECI (retail) for the three employment levels; ECOM and UNR for ln (HIGH/LOW). "
             "Dummies enter the short-run equation only, unrestricted (they are not part of the long-run relation). Bounds "
             "and p-values simulated for the sample size, lag structure and dummies (3,000 replications); decision: level "
             "relation if F and t both lie beyond their I(1) bounds, none if either lies on the I(0) side, otherwise "
             "inconclusive. Long-run coefficients: delta-method Newey–West HAC standard errors in parentheses; ECOM and UNR "
             "coefficients ×100 are percent per percentage point; sales and wage coefficients are elasticities. Bootstrap: "
             "recursive residual bootstrap of the conditional ARDL (999 replications). ***/**/*: p < 0.01/0.05/0.10 "
             "(HAC). The t-statistic tests φ, so conventional significance levels do not apply to it.")
    return "Table IV. ARDL bounds tests and long-run coefficients: retail employment", header, rows, notes, panel_rows, None


# ------------------------------------------------------------------ Table V short-run responses and timing
def fdcell(r):
    return f"{num(100 * r['cum'], 2)}{stars(r['p'])} ({num(100 * r['se'], 2)})"


def leadcell(b):
    return f"{pfmt(b['lead2']['lead_p'])} / {pfmt(b['lead4']['lead_p'])}"


def table_fd(R):
    t4 = R["table4"]
    rows = []
    for v in ["lnRET", "lnRET_HIGH", "lnRET_LOW", "lnREL", "lnHRS_PNS", "lnWAR", "lnNET"]:
        P, F, X = t4["PRE"][v], t4["FULL"][v], t4["FULL_excl_2020_2022"][v]
        rows.append([DEP_LAB[v], fdcell(P["L4"]), fdcell(P["L8"]), leadcell(P), fdcell(F["L4"]), fdcell(F["L8"]),
                     leadcell(F), fdcell(X["L4"]), leadcell(X)])
    header = ["Outcome", "2001–19: 4 quarters", "2001–19: 8 quarters", "2001–19: leads p (2 / 4)",
              "2001–25: 4 quarters", "2001–25: 8 quarters", "2001–25: leads p (2 / 4)",
              "2001–25 excl. 2020–22: 4 quarters", "Excl. 2020–22: leads p (2 / 4)"]
    notes = ("Cumulative response of the outcome (percent) to a one-point rise in ECOM: the sum of the coefficients on "
             "ΔECOM(t) … ΔECOM(t−L+1) in a regression of Δ ln outcome on these terms, a constant and the first differences "
             "of the controls (ln real retail sales, UNR and ln real ECI for retail outcomes; ln real goods GDP and UNR for "
             "warehousing). The 2001–25 regressions include the 2020Q2–Q4 impulse dummies and the 2021 recovery dummy; "
             "the last two columns instead drop 2020Q1–2022Q4 from the estimation sample. Newey–West HAC standard errors "
             "(⌊4(T/100)^(2/9)⌋ lags) in parentheses; ***/**/*: p < 0.01/0.05/0.10. Leads p: HAC Wald test that the "
             "coefficients on ΔECOM(t+1) … ΔECOM(t+J) are jointly zero, J = 2 / 4, estimated together with the four lags; "
             "a small p-value means that future e-commerce growth 'predicts' current employment growth, so the lag "
             "coefficients cannot be read as responses to e-commerce. ln (HIGH/LOW) uses the retail controls; aggregate "
             "hours cover production and nonsupervisory employees.")
    return ("Table V. Short-run responses to e-commerce growth and timing (falsification) tests", header, rows, notes, (), None)


# ------------------------------------------------------------------ Table VI equivalence grid
def jobs(base, dE, m):
    return base * (math.exp(m * dE) - 1)


def table_tost(R):
    S = R["stylised"]; t3 = R["table3"]; t4 = R["table4"]
    rows = []
    specs = [("Long-run ARDL, 2001–25 (HAC)", t3["FULL"]["lnRET"], "lr"),
             ("Long-run ARDL, 2001–19 (HAC)", t3["PRE"]["lnRET"], "lr"),
             ("First differences, 4 quarters, 2001–25", t4["FULL"]["lnRET"]["L4"], "fd"),
             ("First differences, 4 quarters, 2001–19", t4["PRE"]["lnRET"]["L4"], "fd"),
             ("First differences, 4 quarters, 2001–25 excl. 2020–22", t4["FULL_excl_2020_2022"]["lnRET"]["L4"], "fd"),
             ("First differences, 8 quarters, 2001–25", t4["FULL"]["lnRET"]["L8"], "fd")]
    for lab, o, kind in specs:
        th = o["theta"][0] if kind == "lr" else o["cum"]
        c = o["ci_hac"] if kind == "lr" else o["ci"]
        rows.append([lab, num(100 * th, 2), ci(c[0], c[1], 2, 100), pfmt(o["tost"]["-0.0025"]), pfmt(o["tost"]["-0.005"]),
                     pfmt(o["tost"]["-0.01"]), num(100 * o["smallest_rejected"], 2)])
    base = S["RET_2001Q1"]; dEF = S["dECOM_FULL"]; dEP = S["dECOM_PRE"]
    rows.append(["Margin in jobs: 2001Q1–2025Q3 rise in ECOM (thous.)", "", "",
                 num(jobs(base, dEF, -0.0025), 0), num(jobs(base, dEF, -0.005), 0), num(jobs(base, dEF, -0.01), 0), ""])
    rows.append(["Margin in jobs: 2001Q1–2019Q4 rise in ECOM (thous.)", "", "",
                 num(jobs(base, dEP, -0.0025), 0), num(jobs(base, dEP, -0.005), 0), num(jobs(base, dEP, -0.01), 0), ""])
    header = ["Estimator (retail, total)", "θ (% per point)", "95% interval", "TOST p, margin −0.25%", "TOST p, margin −0.5%",
              "TOST p, margin −1.0%", "Smallest effect rejected (%)"]
    notes = (f"TOST: one-sided test of H0: θ ≤ margin against H1: θ > margin with HAC standard errors; a p-value below 0.05 "
             f"means that effects at least as negative as the margin are rejected. The three margins are a grid, not a "
             f"prior expectation; the last two rows convert each into a cumulative job loss, exp(margin × ΔECOM) − 1 "
             f"applied to 2001Q1 retail employment ({num(base, 0)} thousand), for the rise in ECOM over 2001Q1–2025Q3 "
             f"({num(dEF, 2)} points) and 2001Q1–2019Q4 ({num(dEP, 2)} points). For comparison, the BLS 2020–30 projection "
             f"implied a loss of about 587 thousand retail jobs (Dorfman, 2022). Smallest effect rejected: θ̂ − t(0.95)·s.e. "
             f"(one-sided 5%). Specifications as in Tables IV and V.")
    return ("Table VI. Which displacement effects can the data rule out? Equivalence tests for total retail employment",
            header, rows, notes, (), None)


# ------------------------------------------------------------------ Table VII online vs store sales
def table_channels(R):
    rows = []
    for sname in ("FULL", "PRE"):
        rows.append([f"Panel {'A' if sname == 'FULL' else 'B'}. {SAMPLE_LAB[sname]}"])
        for dep in ("lnRET", "lnRET_HIGH", "lnRET_LOW"):
            o = R["table5"][sname][dep]; nm = o["names"]
            cell = lambda v, sc=1, d=3: coef(o["theta"][nm.index(v)], o["se_hac"][nm.index(v)], o["p_hac"][nm.index(v)], d, sc)
            se_ = o["share_effect_mean"]
            rows.append([DEP_LAB[dep], cell("lnEC_R"), cell("lnSTORE_R"), cell("UNR", 100, 2), cell("lnECI_RET_R"),
                         {"No": "None", "Coint.": "Level relation", "Incon.": "Inconclusive"}[o["verdict"]],
                         f"{num(100 * se_['value'], 2)}{stars(se_['p'])} ({num(100 * se_['se'], 2)})"])
    header = ["Outcome", "ln real e-commerce sales", "ln real store sales", "UNR (×100)", "ln real ECI, retail",
              "Bounds decision", "Implied effect of ECOM at constant total sales (% per point)"]
    notes = ("Long-run coefficients of conditional ARDL models in which real e-commerce and real non-e-commerce (store) "
             "sales replace ECOM and total sales; same dummies, lag selection and finite-sample bounds as Table IV. The last "
             "column evaluates the implied semi-elasticity with respect to the e-commerce share, holding total real sales "
             "constant, at the sample-mean share s: (θ_E/s − θ_S/(1 − s))/100, with delta-method HAC standard errors. "
             "HAC standard errors in parentheses; ***/**/*: p < 0.01/0.05/0.10.")
    return ("Table VII. Online and store sales entered separately", header, rows, notes, (0, 4), None)


# ------------------------------------------------------------------ Table VIII warehousing and placebos
def table_sectors(R):
    rows, panel_rows = [], []
    for sname, lab in (("PRE", "Panel A. 2001Q1–2019Q4"), ("FULL", "Panel B. 2001Q1–2025Q3 (dummies as in Table IV)")):
        panel_rows.append(len(rows)); rows.append([lab] + [""] * 5)
        for dep in ["lnWAR", "lnCOU", "lnHLT", "lnPRO", "lnWHL"]:
            o = R["table6"][sname][dep]
            rows.append([DEP_LAB[dep], {"No": "None", "Coint.": "Level relation", "Incon.": "Inconclusive"}[o["verdict"]],
                         coef(o["theta"][0], o["se_hac"][0], o["p_hac"][0], 2, 100), fdcell(o["fd4"]), fdcell(o["fd8"]),
                         leadcell(o)])
    header = ["Sector", "Bounds decision", "Long-run ECOM (×100)", "FD 4 quarters", "FD 8 quarters", "Leads p (2 / 4)"]
    notes = ("Each row: ARDL model of ln employment on ECOM, ln real goods GDP and UNR (Case III, BIC lags, simulated "
             "bounds), and first-difference (FD) cumulative responses as in Table V with the first differences of ln real "
             "goods GDP and UNR as controls. Leads p: HAC Wald test that two / four leads of ΔECOM, added to the four-quarter "
             "FD model, are jointly zero (as in Table V). Couriers and messengers (NAICS 492) are a positive control (parcel "
             "delivery is a direct input to e-commerce); health care, professional and technical services and wholesale "
             "trade are fast-growing or logistics-related sectors with no direct link to online retail and serve as "
             "placebos. Coefficients in percent per percentage point of ECOM; HAC standard errors in parentheses; "
             "***/**/*: p < 0.01/0.05/0.10. "
             + "".join(f"The 2001–19 health care model has an adjustment coefficient of {num(R['table6']['PRE']['lnHLT']['phi'], 4)}, "
                       "so its long-run coefficient is not informative."
                       for _ in [0] if abs(R["table6"]["PRE"]["lnHLT"]["phi"]) < 0.005))
    return ("Table VIII. Warehousing, couriers and placebo sectors", header, rows, notes, tuple(panel_rows), None)


# ------------------------------------------------------------------ Supplement tables
def table_S_validation(Vd):
    rows = [["Dickey–Fuller 5% critical value, constant, T = 100", num(Vd["DF_c_5"], 2), f"{num(mackinnoncrit(1, 'c', 100)[1], 2)} (MacKinnon, 2010)"],
            ["Dickey–Fuller 5% critical value, constant and trend, T = 100", num(Vd["DF_ct_5"], 2), f"{num(mackinnoncrit(1, 'ct', 100)[1], 2)} (MacKinnon, 2010)"],
            ["KPSS 5% critical value, level", num(Vd["KPSS_5"], 3), "0.463 (Kwiatkowski et al., 1992)"],
            ["PSS F bounds, Case III, k = 4, 5%", f"{num(Vd['PSS_F_I0'], 2)} / {num(Vd['PSS_F_I1'], 2)}", "2.86 / 4.01 (Pesaran et al., 2001)"],
            ["PSS t bounds, Case III, k = 4, 5%", f"{num(Vd['PSS_t_I0'], 2)} / {num(Vd['PSS_t_I1'], 2)}", "−2.86 / −3.99 (Pesaran et al., 2001)"],
            ["Zivot–Andrews Model C, 5%", num(Vd["ZA_C_5"], 2), "−5.08 (Zivot and Andrews, 1992)"],
            ["Bai–Perron dynamic programme vs brute-force search (ln RET, two breaks)",
             "Identical breaks and SSR" if Vd["BP_identical"] else "DIFFERENT", "–"],
            ["OLS (QR) vs normal equations and lstsq: max. difference in fitted values", f"{Vd['OLS_maxdiff_fitted']:.0e}", "–"],
            ["Sum of squared recursive residuals vs SSR: relative difference", f"{Vd['recres_ssr_reldiff']:.0e}", "–"],
            ["ECM vs ARDL levels form: max. difference in long-run coefficients", f"{Vd['ECM_vs_levels_maxdiff']:.0e}", "–"]]
    rows = [[a, b.replace("e-", "e−"), c] for a, b, c in rows]
    notes = ("Simulation sizes: Dickey–Fuller 20,000 draws (T = 100, no augmentation); KPSS 3,000 (T = 500); PSS 10,000 "
             "(T = 500, ARDL(1,1,1,1,1)); Zivot–Andrews 1,500 (T = 100, no augmentation). Remaining differences are within "
             "Monte Carlo error. The Bai–Perron check compares the dynamic programme with an exhaustive search over all "
             "two-break partitions of ln RET (2001Q1–2025Q3, 10% trimming). The OLS and ECM/levels checks use the baseline "
             f"model of Table IV, Panel A (ARDL order {tuple(Vd['baseline_order'])}); the ECM/levels comparison re-estimates it "
             "in levels and recovers the long-run coefficients as ratios of level coefficients. The recursive-residual "
             "identity is checked on a full-rank simulated design (n = 95, 14 regressors).")
    return ("Table S1. Hand-coded estimators against published critical values and alternative computations",
            ["Check", "This paper's code", "Published / benchmark"], rows, notes, (), None)


def table_S_unitroots(R):
    rows_a, cc, ct = ur_rows(R, "FULL", ["lnHRS_PNS", "lnCOU", "lnHLT", "lnPRO", "lnWHL"])
    rows_b, cc2, ct2 = ur_rows(R, "PRE", UR_MAIN + ["lnHRS_PNS", "lnCOU", "lnHLT", "lnPRO", "lnWHL"])
    rows = [["Panel A. 2001Q1–2025Q3, additional series"]] + rows_a + [["Panel B. 2001Q1–2019Q4"]] + rows_b
    notes = ur_notes(cc, ct, 99) + f" Panel B: T = 76, 5% critical values {num(cc2[1], 2)} / {num(ct2[1], 2)}."
    return ("Table S2. Unit-root and stationarity tests: additional series and the pre-pandemic sample", UR_HDR, rows, notes,
            (0, 1 + len(rows_a)), None)


SUB_LAB = {"R441": "441 Motor vehicles and parts", "R444": "444 Building material and garden",
           "R445": "445 Food and beverages", "R449": "449 Furniture, electronics, appliances",
           "R455": "455 General merchandise", "R456": "456 Health and personal care", "R457": "457 Gasoline stations",
           "R458": "458 Clothing, shoes, jewellery", "R459": "459 Sporting goods, hobby, books, misc."}


def table_S_subsectors(R):
    sc = R["subsector_checks"]
    rows = [["Panel A. Individual subsectors (4-quarter cumulative response, % per point)"]]
    for v, lab in SUB_LAB.items():
        rows.append([lab, fdcell(sc["PRE"]["single"][v]), fdcell(sc["FULL"]["single"][v])])
    pB = len(rows)
    rows.append(["Panel B. Alternative exposure groupings: HIGH / ln (HIGH/LOW)"])
    for g in sc["PRE"]["groups"]:
        P, F = sc["PRE"]["groups"][g], sc["FULL"]["groups"][g]
        rows.append([g[0].upper() + g[1:] if g != "baseline" else "Baseline grouping",
                     f"{fdcell(P['HIGH'])} / {fdcell(P['REL'])}", f"{fdcell(F['HIGH'])} / {fdcell(F['REL'])}"])
    pC = len(rows)
    rows.append(["Panel C. Sub-periods (no dummies): total / HIGH / LOW / ln (HIGH/LOW) / warehousing"])
    for lab, s in sc["subsamples"].items():
        rows.append([lab, " / ".join(fdcell(s[v]) for v in ["lnRET", "lnRET_HIGH", "lnRET_LOW"]),
                     " / ".join(fdcell(s[v]) for v in ["lnREL", "lnWAR"])])
    header = ["", "2001Q1–2019Q4", "2001Q1–2025Q3"]
    notes = ("First-difference cumulative responses as in Table V (four lags of ΔECOM; retail controls; dummies as in "
             "Table V for 2001–25). Panel C reports, for each sub-period, the responses of total, HIGH and LOW retail "
             "employment in the first data column and of ln (HIGH/LOW) and warehousing in the second; the 2001–19 period "
             "excluding 2008Q1–2009Q4 drops those quarters from the estimation sample. HAC standard errors in parentheses; "
             "***/**/*: p < 0.01/0.05/0.10.")
    return ("Table S3. Retail subsectors, alternative exposure groupings and sub-periods", header, rows, notes, (0, pB, pC), None)


def table_S_robust(R):
    rows = []
    for name, row in R["robustness"].items():
        code, lab = name.split(" ", 1)
        r = [f"{code} {lab}"]
        for dep in ("lnRET", "lnRET_HIGH", "lnRET_LOW"):
            o = row[dep]
            r += [f"{num(100 * o['theta'], 2)}{stars(o['p'])}", {"No": "No", "Coint.": "Yes", "Incon.": "Incon.", "-": "–"}[o["verdict"]],
                  f"{num(100 * o['fd_cum'], 2)}{stars(o['fd_p'])}"]
        rows.append(r)
    header = ["Specification", "RET: LR", "RET: level rel.", "RET: FD4", "HIGH: LR", "HIGH: level rel.", "HIGH: FD4",
              "LOW: LR", "LOW: level rel.", "LOW: FD4"]
    notes = ("LR: long-run ECOM coefficient of the conditional ARDL (percent per point; HAC p-values: ***/**/* p < "
             "0.01/0.05/0.10). Level rel.: finite-sample bounds decision (F and t jointly; bounds re-simulated for each "
             "specification and lag structure, 1,000 replications). FD4: four-quarter cumulative first-difference response. "
             "R0 is the baseline (Tables IV and V). R1 replaces the impulse and recovery dummies by a single 2020Q2–Q4 "
             "dummy; R2 adds the 2021 recovery dummy to it; R3 keeps only the impulse dummies; R4 adds the growth of real "
             "disposable income (stimulus payments) to the short-run equation; R5 adds a step dummy from 2018Q4 (Amazon's "
             "$15 wage floor, effective 1 November 2018); R6 adds a permanent level shift from 2020Q2 to the long-run "
             "relation (bounds test not applicable); R7 drops the wage; R8 measures the wage by real AHE of production and "
             "nonsupervisory workers; R9 and R10 replace real retail sales by real GDP and real disposable income; R11 adds "
             "a linear trend (Case V); R12 selects lags by AIC; R13 starts in 2000Q1 (with the AHE wage, as the ECI starts "
             "in 2001); R14 ends in 2026Q3 (its 2025Q4 CPI and UNR average two months); R15 is the pre-pandemic sample. "
             "The FD columns of R6, R11 and R12 equal the baseline because these changes affect only the levels model.")
    return ("Table S4. Robustness of the retail estimates", header, rows, notes, (), None)


def table_S_ty(R):
    rows = []
    for sname in ("PRE", "FULL"):
        for v in ["lnRET", "lnRET_HIGH", "lnREL", "lnWAR"]:
            for lab, key in [(f"ECOM → {VAR_LAB[v]}", f"ECOM->{v}"), (f"{VAR_LAB[v]} → ECOM", f"{v}->ECOM")]:
                o = R["table7"][sname][key]
                rows.append([SAMPLE_LAB[sname], lab, str(o["k"]), num(o["chi2"], 2), pfmt(o["p"]), pfmt(o["p_boot"]),
                             f"{pfmt(o['p_bic'])} (k = {o['k_bic']})", pfmt(o["minBG4"])])
    header = ["Sample", "Direction", "k (AIC)", "χ²", "p (asymptotic)", "p (bootstrap)", "p (BIC lags)", "Min. BG(4) p"]
    notes = ("Bivariate VAR(k + 1) in levels with dmax = 1 (Toda and Yamamoto, 1995); modified Wald test on the first k lags "
             "of the causing variable; k chosen by AIC (maximum 6) and, in the BIC column, by BIC. The 2001–25 systems "
             "include the 2020Q2–Q4 impulse dummies and the 2021 recovery dummy as exogenous terms. Bootstrap: residual "
             "bootstrap under the null (Hacker and Hatemi-J, 2006), 999 replications. Min. BG(4): smallest Breusch–Godfrey "
             "p-value of the two VAR equations.")
    return ("Table S5. Toda–Yamamoto Granger-causality tests", header, rows, notes, (), None)


def table_S_breaks(R):
    rows = []
    for v in ["ECOM", "lnRET", "lnRET_HIGH", "lnRET_LOW", "lnWAR"]:
        o = R["table8"][v]
        for s in o["segments"]:
            sc = 1 if v == "ECOM" else 100
            rows.append([VAR_LAB[v], s["seg"], str(s["n"]), f"{num(sc * s['slope'], 3)}{stars(s['p'])}", num(sc * s["se"], 3)])
        rows.append([VAR_LAB[v], "Chow F at 2020Q2 / 2018Q4 (p)",
                     "", f"{num(o['chow2020Q2'][0], 2)} ({pfmt(o['chow2020Q2'][1])})", f"{num(o['chow2018Q4'][0], 2)} ({pfmt(o['chow2018Q4'][1])})"])
        rows.append([VAR_LAB[v], "Breaks by BIC / LWZ", "", ", ".join(o["bic_breaks"]) or "none", ", ".join(o["lwz_breaks"]) or "none"])
    header = ["Series", "Segment", "n", "Slope per quarter", "HAC s.e."]
    notes = ("Segmented trend model y_t = a_j + b_j t, global SSR minimisation (Bai and Perron, 2003) with up to five breaks "
             "and 10% trimming; segments shown for the BIC-selected partition; LWZ: criterion of Liu et al. (1997). Slopes "
             "of ln series in percent per quarter; ECOM in percentage points per quarter. Newey–West HAC standard errors "
             "within each segment; ***/**/*: p < 0.01/0.05/0.10. Chow F-tests on the same trend model, 2001Q1–2025Q3. "
             "Trend breaks are descriptive: they locate changes in growth rates, not their causes.")
    return ("Table S6. Structural breaks in trend growth, 2001Q1–2025Q3", header, rows, notes, (), None)


def table_S_wages(R):
    w = R["wages"]
    rows = [["Change in 2020Q2 (% q/q), nominal",
             num(w["ECI_RET_nominal_2020Q2_pct"], 2), num(w["AHE_ALL_nominal_2020Q2_pct"], 2), num(w["AHE_PNS_nominal_2020Q2_pct"], 2)],
            ["Change in 2020Q2 (% q/q), real", num(w["ECI_RET_R_2020Q2_pct"], 2), num(w["AHE_ALL_R_2020Q2_pct"], 2), num(w["AHE_PNS_R_2020Q2_pct"], 2)],
            ["Real change 2006Q2–2025Q3 (%)", num(w["ECI_RET_R_chg_2006Q2_2025Q3_pct"], 2), num(w["AHE_ALL_R_chg_2006Q2_2025Q3_pct"], 2), "–"],
            ["Real change 2001Q1–2025Q3 (%)", num(w["ECI_RET_R_chg_FULL_pct"], 2), "–", num(w["AHE_PNS_R_chg_FULL_pct"], 2)],
            ["Real change 2001Q1–2019Q4 (%)", num(w["ECI_RET_R_chg_PRE_pct"], 2), "–", num(w["AHE_PNS_R_chg_PRE_pct"], 2)],
            ["Real change 2019Q4–2025Q3 (%)", num(w["ECI_RET_R_chg_POST_pct"], 2), "–", num(w["AHE_PNS_R_chg_POST_pct"], 2)]]
    g = w["gap_on_dRET"]
    notes = (f"ECI: Employment Cost Index, wages and salaries, private industry, retail trade (fixed employment weights, "
             f"so composition changes do not move it). AHE: average hourly earnings of all employees (from 2006M3) and of "
             f"production and nonsupervisory employees, retail trade. Real values deflated by the CPI-U. Composition test, "
             f"2006Q2–2025Q3: the quarterly growth of ln(AHE, all employees) − ln(ECI) is negatively related to retail "
             f"employment growth (correlation {num(w['corr_gap_dRET'], 2)}; {num(w['corr_gap_dRET_excl2020'], 2)} excluding "
             f"2020Q2–Q3; OLS slope {num(g['b'], 3)}, HAC p = {pfmt(g['p'])}, n = {g['n']}): average earnings rise relative "
             f"to the fixed-weight index when employment falls, as composition bias implies (Solon et al., 1994). "
             f"The real private-industry ECI rose {num(w['ECI_PRIV_R_chg_FULL_pct'], 2)}% over 2001Q1–2025Q3.")
    return ("Table S7. Retail pay measures and composition bias", ["", "ECI, retail", "AHE, all employees", "AHE, prod./nonsup."],
            rows, notes, (), None)


def table_S_ecom(R):
    S = R["stylised"]
    rows = [["ECOM, 2020Q1 (%)", num(S["ecom_2020Q1"], 2)],
            ["ECOM, 2020Q2 (%)", num(S["ecom_2020Q2"], 2)],
            ["ECOM, 2020Q2, store sales held at 2020Q1 level (%)", num(S["ecom_2020Q2_store_const"], 2)],
            ["Change 2020Q1–Q2 (points): total", num(S["jump_total"], 2)],
            ["   due to e-commerce growth", num(S["jump_from_ec_growth"], 2)],
            ["   due to the fall in store sales", num(S["jump_from_store_fall"], 2)],
            ["Real e-commerce / store sales growth, 2020Q2 (%)", f"{num(S['ec_real_growth_2020Q2_pct'], 1)} / {num(S['store_real_growth_2020Q2_pct'], 1)}"],
            ["Share of e-commerce sold by nonstore retailers, 2018 / 2019 / 2024Q4–2025Q3 (%)",
             f"{num(S['nonstore_share_of_ecom_2018'], 1)} / {num(S['nonstore_share_of_ecom_2019'], 1)} / {num(S['nonstore_share_of_ecom_2024Q4_2025Q3'], 1)}"],
            ["ECOM (NSA), 2018 / 2024Q4–2025Q3 (%)", f"{num(S['ecom_NSA_2018'], 2)} / {num(S['ecom_NSA_2024Q4_2025Q3'], 2)}"],
            ["Lower bound of τ (nonstore e-commerce / total sales), 2018 / 2024Q4–2025Q3 (%)",
             f"{num(S['tau_low_2018'], 2)} / {num(S['tau_low_2024Q4_2025Q3'], 2)}"],
            ["Ratio of the rise in ECOM to the rise in the lower bound of τ", num(S["ratio_dECOM_to_dtau_low"], 2)],
            ["E-commerce penetration 2024Q4–2025Q3 (%): motor vehicles and parts", num(S["ecom_penetration_MV_2024Q4_2025Q3"], 1)],
            ["   furniture, building materials and electronics", num(S["ecom_penetration_FBE_2024Q4_2025Q3"], 1)],
            ["   clothing and general merchandise", num(S["ecom_penetration_CGM_2024Q4_2025Q3"], 1)],
            ["   all other store groups (food, health, sporting goods/books, miscellaneous incl. gasoline)", num(S["ecom_penetration_OTH_2024Q4_2025Q3"], 1)],
            ["   nonstore retailers", num(S["ecom_penetration_NONSTORE_2024Q4_2025Q3"], 1)]]
    notes = ("Seasonally adjusted Census series for the 2020 decomposition (real values, PCE goods deflator); not seasonally "
             "adjusted supplemental Table 3 of the Quarterly Retail E-Commerce report (available from 2018Q1, NAICS 2017 "
             "kind-of-business basis) for the remaining rows, summed over four quarters. τ is the share of retail "
             "distribution tasks moved out of stores (Section 3.1); its lower bound assumes that all e-commerce sales of "
             "store-based retailers are fulfilled with store labour.")
    return ("Table S8. The e-commerce share: the 2020 jump, store fulfilment and penetration by kind of business",
            ["", "Value"], rows, notes, (), None)
