"""02_analysis.py - Every estimate reported in the revised paper (tables, text statistics, supplement).
Run after 01_data.py. Writes results/results.json and results/results.txt.
All simulations and bootstraps use fixed seeds. Use --fast for a quick check with few replications.
"""
import os, sys, json, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from econ import *  # noqa

OUT = os.path.join(HERE, "..", "results"); os.makedirs(OUT, exist_ok=True)
FAST = "--fast" in sys.argv
R_BOUNDS, R_BOOT, R_TY, R_ROB = (300, 199, 99, 200) if FAST else (3000, 999, 999, 1000)

A = pd.read_csv(os.path.join(HERE, "..", "data", "quarterly.csv"), index_col=0)
A["lnREL"] = A["lnRET_HIGH"] - A["lnRET_LOW"]
A["dlnDPI"] = A["lnDPI"].diff()
SAMPLES = {"FULL": ("2001Q1", "2025Q3"), "PRE": ("2001Q1", "2019Q4")}
FIX = {"FULL": ["I20Q2", "I20Q3", "I20Q4", "D_REC"], "PRE": []}
XR = ["ECOM", "lnSALES_R", "UNR", "lnECI_RET_R"]          # retail models
XW = ["ECOM", "lnGDP_GOODS", "UNR"]                       # warehousing and placebo sectors
CR = ["lnSALES_R", "UNR", "lnECI_RET_R"]                  # controls in first differences (retail)
CW = ["lnGDP_GOODS", "UNR"]
MARGINS = [-0.0025, -0.005, -0.010]
res, lines = {}, []


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)


def sample(name, start=None, end=None):
    s, e = SAMPLES[name]
    return A.loc[start or s:end or e].copy()


def nw_lags(T):
    return int(np.floor(4 * (T / 100) ** (2 / 9)))


def fixed_mat(d, cols):
    return d[cols].values if cols else None


def conv(o):
    if isinstance(o, dict): return {str(k): conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [conv(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.ndarray): return conv(o.tolist())
    return o


# ======================================================================== ARDL machinery
def ardl_full(d, dep, xv, fixc, orders_mixed=None, boot=True, diag=True, crit="bic", trend=False, reps=R_BOUNDS, seed=2025):
    y = d[dep].values; X = d[xv].values; f = fixed_mat(d, fixc)
    p, q = select_ardl(y, X, fixed=f, crit=crit, trend=trend)
    a = ARDL(y, X, p, q, fixed=f, trend=trend)
    k = len(xv)
    pv = 2 * stats.t.sf(np.abs(a.theta / a.se_hac), a.m.df)
    out = dict(order=[p] + list(q), F=a.F, t=a.t_phi, phi=a.phi, half_life=a.half_life, n=a.m.n,
               adj_r2=a.m.r2_adj, theta=list(a.theta), se_hac=list(a.se_hac), se_ols=list(a.se_ols), p_hac=list(pv),
               df=a.m.df, names=xv, bic=a.m.bic)
    sets = [("I0", [0] * k), ("I1", [1] * k)] + ([("mixed", orders_mixed)] if orders_mixed else [])
    for lab, o in sets:
        F, T = simulate_bounds(len(d), p, q, k, fixed=f, reps=reps, orders=o, seed=seed, trend=trend)
        out[lab] = dict(F_cv5=np.quantile(F, .95), t_cv5=np.quantile(T, .05), pF=np.mean(F >= a.F), pt=np.mean(T <= a.t_phi))
    c1F, c1t = out["I1"]["F_cv5"], out["I1"]["t_cv5"]; c0F, c0t = out["I0"]["F_cv5"], out["I0"]["t_cv5"]
    out["verdict"] = "Coint." if (a.F > c1F and a.t_phi < c1t) else ("No" if (a.F < c0F or a.t_phi > c0t) else "Incon.")
    if diag:
        m = a.m_ols
        t_idx = np.arange(4, len(y))
        lev_fit = y[t_idx - 1] + m.fit
        out["diag"] = dict(BG4=breusch_godfrey(m, 4), BP=breusch_pagan(m), JB=jarque_bera(m),
                           RESET2=reset(m, 2, lev_fit), RESET3=reset(m, 3, lev_fit))
        W, band, S, w = cusum(m.y, m.X)
        kk = m.X.shape[1]
        line = np.arange(1, len(S) + 1) / len(S)
        out["cusum_max_ratio"] = float(np.max(np.abs(W) / band))
        out["cusumsq_maxdev"] = float(np.max(np.abs(S - line))); out["cusumsq_cv"] = float(cusumsq_cv(m.n, kk))
        out["cusum_path"] = dict(W=list(W), band=list(band), S=list(S), line=list(line), q=list(d.index[4 + kk:]))
    if boot:
        B = ardl_bootstrap(y, X, p, q, fixed=f, reps=R_BOOT, seed=7, trend=trend)
        out["boot_ci"] = [list(np.percentile(B[:, j], [2.5, 97.5])) for j in range(k)]
        out["boot_share_le"] = {str(m_): float(np.mean(B[:, 0] <= m_)) for m_ in MARGINS}
    i = 0
    th, se, df_ = a.theta[i], a.se_hac[i], a.m.df
    out["tost"] = {str(m_): float(stats.t.sf((th - m_) / se, df_)) for m_ in MARGINS}
    out["ci_hac"] = [th - stats.t.ppf(.975, df_) * se, th + stats.t.ppf(.975, df_) * se]
    out["ci_ols"] = [th - stats.t.ppf(.975, df_) * a.se_ols[0], th + stats.t.ppf(.975, df_) * a.se_ols[0]]
    out["smallest_rejected"] = th - stats.t.ppf(.95, df_) * se
    out["model"] = a
    return out


def strip(o):
    return {k: v for k, v in o.items() if k != "model"}


# ======================================================================== first-difference distributed lags
def fd_block(d, dep, ctrl, dums, L=4, leads=0, drop=None):
    """Delta dep_t = c + sum_{l=0}^{L-1} b_l Delta ECOM_{t-l} [+ sum_{j=1}^{leads} a_j Delta ECOM_{t+j}]
                     + g' Delta ctrl_t + dummies_t + e_t.
    Reports the cumulative response sum(b_l) with Newey-West HAC standard errors and, if leads > 0, the
    HAC Wald p-value of H0: a_1 = ... = a_leads = 0 (falsification test). `drop` = (first, last) quarter
    window whose observations are excluded from the estimation sample (lags still use the actual data)."""
    y = np.diff(d[dep].values); dE = np.diff(d["ECOM"].values); n = len(d); idx = list(d.index)
    t = np.arange(L - 1, n - 1 - leads)
    if drop is not None:
        t = np.array([i for i in t if not (drop[0] <= idx[i + 1] <= drop[1])])
    Z = [np.ones(len(t))] + [dE[t - l] for l in range(L)] + [dE[t + j] for j in range(1, leads + 1)] + \
        [np.diff(d[v].values)[t] for v in ctrl] + [d[c].values[t + 1] for c in dums]
    Z = np.column_stack(Z)
    keep = [0] + [j for j in range(1, Z.shape[1]) if np.any(Z[:, j] != 0)]   # dummies that are all zero after `drop`
    Z = Z[:, keep]
    hl = nw_lags(len(t))
    m = OLS(y[t], Z, hac_lags=hl); mo = OLS(y[t], Z)
    R = np.zeros(Z.shape[1]); R[1:L + 1] = 1
    s = R @ m.b; se = np.sqrt(R @ m.V @ R); seo = np.sqrt(R @ mo.V_ols @ R); df_ = m.df
    tc = stats.t.ppf(.975, df_)
    out = dict(cum=s, se=se, se_ols=seo, p=2 * stats.t.sf(abs(s / se), df_), p_ols=2 * stats.t.sf(abs(s / seo), df_),
               ci=[s - tc * se, s + tc * se], n=m.n, hac_lags=hl, BG4=breusch_godfrey(mo, 4),
               tost={str(m_): float(stats.t.sf((s - m_) / se, df_)) for m_ in MARGINS},
               smallest_rejected=s - stats.t.ppf(.95, df_) * se,
               first=idx[t[0] + 1], last=idx[t[-1] + 1])
    if leads:
        Rl = np.zeros((leads, Z.shape[1]))
        for j in range(leads):
            Rl[j, 1 + L + j] = 1
        W = m.wald(Rl)
        out["lead_p"] = float(stats.chi2.sf(W, leads)); out["lead_sum"] = float(Rl.sum(0) @ m.b)
    return out


# ======================================================================== 1. descriptives and stylised facts
log("=== Table I: descriptives ===")
dF = sample("FULL"); dP = sample("PRE"); dPost = A.loc["2020Q1":"2025Q3"]
VARS = ["RET", "RET_HIGH", "RET_LOW", "R444", "WAR", "NET", "ECOM", "SALES_R", "EC_R", "STORE_R", "UNR",
        "ECI_RET_R", "AHE_PNS_R", "HRS_PNS", "GDP_GOODS"]
t1 = {}
for v in VARS:
    t1[v] = [dF[v].mean(), dF[v].std(), dP[v].mean(), dP[v].std(), dPost[v].mean(), dPost[v].std(),
             dF[v].iloc[0], dF[v].iloc[-1]]
    log(v, np.round(t1[v], 3))
res["table1"] = t1

sf = {}
q1, q2 = "2020Q1", "2020Q2"
E1, S1, E2, S2 = A.loc[q1, "EC_R"], A.loc[q1, "STORE_R"], A.loc[q2, "EC_R"], A.loc[q2, "STORE_R"]
sh = lambda e, s: 100 * e / (e + s)
sf["ecom_2020Q1"] = sh(E1, S1); sf["ecom_2020Q2"] = sh(E2, S2)
sf["ecom_2020Q2_store_const"] = sh(E2, S1)                 # e-commerce growth only
sf["jump_total"] = sf["ecom_2020Q2"] - sf["ecom_2020Q1"]
sf["jump_from_ec_growth"] = sf["ecom_2020Q2_store_const"] - sf["ecom_2020Q1"]
sf["jump_from_store_fall"] = sf["jump_total"] - sf["jump_from_ec_growth"]
sf["ec_real_growth_2020Q2_pct"] = 100 * (E2 / E1 - 1); sf["store_real_growth_2020Q2_pct"] = 100 * (S2 / S1 - 1)
# share of e-commerce sold by nonstore retailers (NSA, 4-quarter sums)
ns = A[["EC_NSA", "NONSTORE_EC_NSA"]].dropna()
for lab, (a_, b_) in {"2018": ("2018Q1", "2018Q4"), "2019": ("2019Q1", "2019Q4"), "2024Q4_2025Q3": ("2024Q4", "2025Q3")}.items():
    x = ns.loc[a_:b_].sum()
    sf[f"nonstore_share_of_ecom_{lab}"] = 100 * x["NONSTORE_EC_NSA"] / x["EC_NSA"]
x4 = A.loc["2024Q4":"2025Q3"].sum()
for g_ in ["MV", "FBE", "CGM", "OTH", "NONSTORE"]:
    sf[f"ecom_penetration_{g_}_2024Q4_2025Q3"] = 100 * x4[f"{g_}_EC_NSA"] / x4[f"{g_}_SALES_NSA"]
sf["ecom_penetration_total_2024Q4_2025Q3_NSA"] = 100 * x4["EC_NSA"] / x4["SALES_NSA"]
# bounds on the growth of tau (share of distribution tasks moved out of stores), Section 3.2:
# tau_low = nonstore e-commerce / total sales (all store-retailer online orders fulfilled in stores, kappa = 1)
# tau_high = ECOM (no store fulfilment, kappa = 0)
x18 = A.loc["2018Q1":"2018Q4"].sum()
for lab_, xx in [("2018", x18), ("2024Q4_2025Q3", x4)]:
    sf[f"ecom_NSA_{lab_}"] = 100 * xx["EC_NSA"] / xx["SALES_NSA"]
    sf[f"tau_low_{lab_}"] = 100 * xx["NONSTORE_EC_NSA"] / xx["SALES_NSA"]
sf["d_ecom_NSA_2018_2025"] = sf["ecom_NSA_2024Q4_2025Q3"] - sf["ecom_NSA_2018"]
sf["d_tau_low_2018_2025"] = sf["tau_low_2024Q4_2025Q3"] - sf["tau_low_2018"]
sf["ratio_dECOM_to_dtau_low"] = sf["d_ecom_NSA_2018_2025"] / sf["d_tau_low_2018_2025"]
sf["ECOM_2001Q1"] = dF.ECOM.iloc[0]; sf["ECOM_2019Q4"] = dP.ECOM.iloc[-1]; sf["ECOM_2025Q3"] = dF.ECOM.iloc[-1]
sf["dECOM_FULL"] = dF.ECOM.iloc[-1] - dF.ECOM.iloc[0]; sf["dECOM_PRE"] = dP.ECOM.iloc[-1] - dP.ECOM.iloc[0]
for v in ["RET", "RET_HIGH", "RET_LOW", "R444", "WAR", "NET"]:
    sf[f"{v}_2001Q1"] = dF[v].iloc[0]; sf[f"{v}_2019Q4"] = dP[v].iloc[-1]; sf[f"{v}_2025Q3"] = dF[v].iloc[-1]
    sf[f"{v}_chg_FULL"] = dF[v].iloc[-1] - dF[v].iloc[0]
    sf[f"{v}_chg_FULL_pct"] = 100 * (dF[v].iloc[-1] / dF[v].iloc[0] - 1)
    sf[f"{v}_chg_PRE_pct"] = 100 * (dP[v].iloc[-1] / dP[v].iloc[0] - 1)
    sf[f"{v}_chg_POST_pct"] = 100 * (dF[v].iloc[-1] / dP[v].iloc[-1] - 1)
sf["HIGH_peak_q"] = dF.RET_HIGH.idxmax(); sf["HIGH_peak"] = dF.RET_HIGH.max()
sf["WAR_peak_q"] = dF.WAR.idxmax(); sf["WAR_peak"] = dF.WAR.max()
sf["RET_2025_avg_Q1Q3"] = A.loc["2025Q1":"2025Q3", "RET"].mean()
# 2020Q2 retail loss
sf["RET_drop_2020Q2"] = A.loc["2020Q1", "RET"] - A.loc["2020Q2", "RET"]
# recession episodes: reference quarter = quarter of the NBER business-cycle peak (Dec 2007 -> 2007Q4;
# Feb 2020 -> 2019Q4, the last full quarter before the peak month); trough = minimum within the window;
# recovered = first quarter after the trough with employment at or above the reference level
def episode(series, ref_q, trough_window):
    s = A[series]
    pk = ref_q; tr = s.loc[trough_window[0]:trough_window[1]].idxmin()
    rec = s.loc[tr:]
    back = rec[rec >= s[pk]]
    rq = back.index[0] if len(back) else None
    qi = list(A.index)
    return dict(peak_q=pk, peak=s[pk], trough_q=tr, trough=s[tr], fall_pct=100 * (s[tr] / s[pk] - 1),
                quarters_to_trough=qi.index(tr) - qi.index(pk),
                recovered_q=rq, quarters_to_recover=(qi.index(rq) - qi.index(pk)) if rq else None,
                dECOM_peak_trough=A.loc[tr, "ECOM"] - A.loc[pk, "ECOM"],
                dECOM_peak_recovery=(A.loc[rq, "ECOM"] - A.loc[pk, "ECOM"]) if rq else None,
                dUNR_peak_trough=A.loc[tr, "UNR"] - A.loc[pk, "UNR"])
sf["GFC"] = {v: episode(v, "2007Q4", ("2008Q1", "2011Q4")) for v in ["RET", "RET_HIGH", "RET_LOW", "WAR"]}
sf["COVID"] = {v: episode(v, "2019Q4", ("2020Q1", "2020Q4")) for v in ["RET", "RET_HIGH", "RET_LOW", "WAR"]}
res["stylised"] = sf
log("=== stylised ===")
for k_, v_ in sf.items():
    log(k_, v_)

# ======================================================================== 2. unit roots
log("=== Table II: unit roots ===")
UR_VARS = ["lnRET", "lnRET_HIGH", "lnRET_LOW", "lnREL", "lnWAR", "lnNET", "ECOM", "lnSALES_R", "lnEC_R", "lnSTORE_R",
           "UNR", "lnECI_RET_R", "lnGDP_GOODS", "lnHRS_PNS", "lnHLT", "lnPRO", "lnWHL", "lnCOU"]
t2 = {}
for sname in ["FULL", "PRE"]:
    d = sample(sname); Qs = list(d.index); t2[sname] = {}
    for v in UR_VARS:
        y = d[v].values; dy = np.diff(y); z = za(y); zd = za(dy)
        t2[sname][v] = dict(adf_c=adf(y, "c")[0], adf_ct=adf(y, "ct")[0], pp_c=pp(y, "c"), kpss_c=kpss(y, "c", L=nw_lags(len(y))),
                            adf_d=adf(dy, "c")[0], pp_d=pp(dy, "c"), kpss_d=kpss(dy, "c", L=nw_lags(len(dy))),
                            za=z[0], za_break=Qs[z[1]], za_d=zd[0], za_d_break=Qs[zd[1] + 1])
        log(sname, v, {k_: (round(x, 3) if isinstance(x, float) else x) for k_, x in t2[sname][v].items()})
res["table2"] = t2

# ======================================================================== 3. ARDL: retail aggregate and subsectors
log("=== Table III: ARDL retail ===")
t3 = {}
for sname in ["FULL", "PRE"]:
    d = sample(sname); t3[sname] = {}
    for dep in ["lnRET", "lnRET_HIGH", "lnRET_LOW"]:
        o = ardl_full(d, dep, XR, FIX[sname], orders_mixed=[1, 1, 0, 1])
        t3[sname][dep] = strip(o)
        log(sname, dep, "order", o["order"], "F", round(o["F"], 3), "t", round(o["t"], 3), "verdict", o["verdict"],
            "theta", np.round(o["theta"], 4), "p", np.round(o["p_hac"], 3), "boot", np.round(o["boot_ci"][0], 4),
            "BG", round(o["diag"]["BG4"], 3), "pI1", round(o["I1"]["pF"], 3), round(o["I1"]["pt"], 3))
    Xc = d[XR].values; n_ = len(d)
    t3[sname]["VIF"] = [1 / (1 - OLS(Xc[:, j], np.column_stack([np.ones(n_), np.delete(Xc, j, 1)])).r2) for j in range(len(XR))]
res["table3"] = t3

# relative employment ln(HIGH/LOW)
log("=== relative employment ===")
trel = {}
for sname in ["FULL", "PRE"]:
    d = sample(sname)
    o = ardl_full(d, "lnREL", ["ECOM", "UNR"], FIX[sname], orders_mixed=[1, 0])
    trel[sname] = strip(o)
    log(sname, "lnREL", o["order"], "F", round(o["F"], 3), "t", round(o["t"], 3), o["verdict"], "theta", np.round(o["theta"], 4),
        "p", np.round(o["p_hac"], 3), "phi", round(o["phi"], 3), "BG", round(o["diag"]["BG4"], 3))
res["relative"] = trel

# ======================================================================== 4. first differences
log("=== Table IV: first differences ===")
FD_OUT = {"lnRET": CR, "lnRET_HIGH": CR, "lnRET_LOW": CR, "lnREL": CR, "lnWAR": CW, "lnNET": CR, "lnHRS_PNS": CR}
t4 = {}
for sname in ["FULL", "PRE"]:
    d = sample(sname); t4[sname] = {}
    for dep, ctrl in FD_OUT.items():
        t4[sname][dep] = {f"L{L}": fd_block(d, dep, ctrl, FIX[sname], L) for L in (4, 8)}
        t4[sname][dep]["lead2"] = fd_block(d, dep, ctrl, FIX[sname], 4, leads=2)
        t4[sname][dep]["lead4"] = fd_block(d, dep, ctrl, FIX[sname], 4, leads=4)
        r4, r8 = t4[sname][dep]["L4"], t4[sname][dep]["L8"]
        log(sname, dep, "L4", round(r4["cum"], 4), round(r4["se"], 4), round(r4["p"], 3), "L8", round(r8["cum"], 4), round(r8["se"], 4),
            round(r8["p"], 3), "BG", round(r4["BG4"], 3), "n", r4["n"], "| leads2 p", round(t4[sname][dep]["lead2"]["lead_p"], 3),
            "lags|leads2", round(t4[sname][dep]["lead2"]["cum"], 4), round(t4[sname][dep]["lead2"]["p"], 3),
            "| leads4 p", round(t4[sname][dep]["lead4"]["lead_p"], 3))
# full sample with the pandemic window 2020Q1-2022Q4 excluded from estimation
d = sample("FULL"); t4["FULL_excl_2020_2022"] = {}
for dep, ctrl in FD_OUT.items():
    t4["FULL_excl_2020_2022"][dep] = {"L4": fd_block(d, dep, ctrl, [], 4, drop=("2020Q1", "2022Q4")),
                                      "L8": fd_block(d, dep, ctrl, [], 8, drop=("2020Q1", "2022Q4")),
                                      "lead2": fd_block(d, dep, ctrl, [], 4, leads=2, drop=("2020Q1", "2022Q4")),
                                      "lead4": fd_block(d, dep, ctrl, [], 4, leads=4, drop=("2020Q1", "2022Q4"))}
    r4 = t4["FULL_excl_2020_2022"][dep]["L4"]
    log("FULL excl 2020-22", dep, "L4", round(r4["cum"], 4), round(r4["se"], 4), round(r4["p"], 3), "n", r4["n"])
res["table4"] = t4

# ======================================================================== 4b. subsector checks
log("=== subsector checks ===")
sub = {}
GROUPS = {"baseline": (["R449", "R455", "R458", "R459"], ["R441", "R445", "R456", "R457"]),
          "R444 in HIGH": (["R449", "R455", "R458", "R459", "R444"], ["R441", "R445", "R456", "R457"]),
          "R444 in LOW": (["R449", "R455", "R458", "R459"], ["R441", "R445", "R456", "R457", "R444"]),
          "R456 in HIGH": (["R449", "R455", "R458", "R459", "R456"], ["R441", "R445", "R457"]),
          "HIGH without R455": (["R449", "R458", "R459"], ["R441", "R445", "R456", "R457"]),
          "R459 in LOW": (["R449", "R455", "R458"], ["R441", "R445", "R456", "R457", "R459"]),
          "HIGH = R455 + R458 only": (["R455", "R458"], ["R441", "R445", "R456", "R457"])}
for sname in ["PRE", "FULL"]:
    d = sample(sname); sub[sname] = {"single": {}, "groups": {}}
    for v in ["R441", "R444", "R445", "R449", "R455", "R456", "R457", "R458", "R459"]:
        sub[sname]["single"][v] = fd_block(d, "ln" + v, CR, FIX[sname], 4)
        log(sname, v, round(sub[sname]["single"][v]["cum"], 4), round(sub[sname]["single"][v]["p"], 3))
    for g, (hi, lo) in GROUPS.items():
        dd = d.copy(); dd["h"] = np.log(dd[hi].sum(1)); dd["l"] = np.log(dd[lo].sum(1)); dd["r"] = dd["h"] - dd["l"]
        sub[sname]["groups"][g] = {"HIGH": fd_block(dd, "h", CR, FIX[sname], 4), "REL": fd_block(dd, "r", CR, FIX[sname], 4)}
        log(sname, g, "HIGH", round(sub[sname]["groups"][g]["HIGH"]["cum"], 4), round(sub[sname]["groups"][g]["HIGH"]["p"], 3),
            "REL", round(sub[sname]["groups"][g]["REL"]["cum"], 4), round(sub[sname]["groups"][g]["REL"]["p"], 3))
subs = {}
for lab, (a_, b_, drop) in {"2001Q1-2007Q4": ("2001Q1", "2007Q4", None), "2010Q1-2019Q4": ("2010Q1", "2019Q4", None),
                            "2001Q1-2019Q4 excl. 2008Q1-2009Q4": ("2001Q1", "2019Q4", ("2008Q1", "2009Q4"))}.items():
    d = A.loc[a_:b_]; subs[lab] = {}
    for dep in ["lnRET", "lnRET_HIGH", "lnRET_LOW", "lnREL", "lnWAR"]:
        subs[lab][dep] = fd_block(d, dep, CW if dep == "lnWAR" else CR, [], 4, drop=drop)
        log(lab, dep, round(subs[lab][dep]["cum"], 4), round(subs[lab][dep]["p"], 3), subs[lab][dep]["n"])
sub["subsamples"] = subs
res["subsector_checks"] = sub
# implied cumulative effects in jobs for the retail long-run and FD estimates
imp = {}
for sname in ["FULL", "PRE"]:
    d = sample(sname); dE = d.ECOM.iloc[-1] - d.ECOM.iloc[0]
    base = {"lnRET": d.RET.iloc[0], "lnRET_HIGH": d.RET_HIGH.iloc[0]}
    imp[sname] = {"dECOM": dE}
    for dep, b in base.items():
        lr = t3[sname][dep]; fd4 = t4[sname][dep]["L4"]
        imp[sname][dep] = dict(
            lr_point_jobs=b * (np.exp(dE * lr["theta"][0]) - 1), lr_lo_jobs=b * (np.exp(dE * lr["ci_hac"][0]) - 1),
            lr_hi_jobs=b * (np.exp(dE * lr["ci_hac"][1]) - 1),
            fd_point_jobs=b * (np.exp(dE * fd4["cum"]) - 1), fd_lo_jobs=b * (np.exp(dE * fd4["ci"][0]) - 1),
            fd_hi_jobs=b * (np.exp(dE * fd4["ci"][1]) - 1), base=b)
res["implied"] = imp
log("implied", json.dumps(conv(imp), indent=0))

# ======================================================================== 5. online and store sales separately
log("=== Table V: online vs store sales ===")
t5 = {}
for sname in ["FULL", "PRE"]:
    d = sample(sname); t5[sname] = {}
    for dep in ["lnRET", "lnRET_HIGH", "lnRET_LOW"]:
        o = ardl_full(d, dep, ["lnEC_R", "lnSTORE_R", "UNR", "lnECI_RET_R"], FIX[sname], orders_mixed=[1, 1, 0, 1], boot=False, diag=False)
        a = o["model"]
        # implied semi-elasticity w.r.t. the share (per percentage point) at constant total sales:
        # dlnL/ds = b_E/s - b_S/(1-s), s = share in [0,1]; per point = /100
        out = strip(o)
        V = a.m.V
        i0 = a.lev0; phi = a.phi; bE, bS = a.m.b[i0 + 1], a.m.b[i0 + 2]
        for lab, s_ in [("mean", d.ECOM.mean() / 100), ("end", d.ECOM.iloc[-1] / 100)]:
            thE, thS = -bE / phi, -bS / phi
            g = np.zeros(len(a.m.b))
            # theta_s = (thE/s - thS/(1-s))/100 ; derivatives w.r.t. phi, bE, bS
            c1, c2 = 1 / s_ / 100, -1 / (1 - s_) / 100
            g[i0] = (bE * c1 + bS * c2) / phi ** 2
            g[i0 + 1] = -c1 / phi
            g[i0 + 2] = -c2 / phi
            val = thE * c1 + thS * c2; se_ = np.sqrt(g @ V @ g)
            out[f"share_effect_{lab}"] = dict(s=s_, value=val, se=se_, p=2 * stats.t.sf(abs(val / se_), a.m.df))
        t5[sname][dep] = out
        log(sname, dep, o["order"], o["verdict"], "theta", np.round(o["theta"], 4), "p", np.round(o["p_hac"], 3),
            "share effect mean", round(out["share_effect_mean"]["value"], 4), round(out["share_effect_mean"]["p"], 3))
res["table5"] = t5

# ======================================================================== 6. warehousing, positive control and placebos
log("=== Table VI: warehousing and placebos ===")
t6 = {}
for sname in ["FULL", "PRE"]:
    d = sample(sname); t6[sname] = {}
    for dep in ["lnWAR", "lnCOU", "lnHLT", "lnPRO", "lnWHL"]:
        o = ardl_full(d, dep, XW, FIX[sname], orders_mixed=[1, 1, 0], boot=(dep == "lnWAR"), diag=True)
        fd4 = fd_block(d, dep, CW, FIX[sname], 4); fd8 = fd_block(d, dep, CW, FIX[sname], 8)
        out = strip(o); out["fd4"] = fd4; out["fd8"] = fd8
        out["lead2"] = fd_block(d, dep, CW, FIX[sname], 4, leads=2)
        out["lead4"] = fd_block(d, dep, CW, FIX[sname], 4, leads=4)
        if dep == "lnWAR":
            out["jobs_per_point_mean"] = o["theta"][0] * d.WAR.mean()
        t6[sname][dep] = out
        log(sname, dep, o["order"], o["verdict"], "F", round(o["F"], 2), "t", round(o["t"], 2), "theta_ECOM", round(o["theta"][0], 4),
            "p", round(o["p_hac"][0], 3), "BG", round(o["diag"]["BG4"], 3), "| FD4", round(fd4["cum"], 4), round(fd4["p"], 3),
            "FD8", round(fd8["cum"], 4), round(fd8["p"], 3),
            "| leads p", round(out["lead2"]["lead_p"], 3), round(out["lead4"]["lead_p"], 3))
res["table6"] = t6

# ======================================================================== 7. Toda-Yamamoto causality
log("=== Toda-Yamamoto ===")
t7 = {}
for sname in ["FULL", "PRE"]:
    d = sample(sname); ex = fixed_mat(d, FIX[sname]); t7[sname] = {}
    for i, v in enumerate(["lnRET", "lnRET_HIGH", "lnREL", "lnWAR"]):
        Y = d[["ECOM", v]].values
        ka = var_lag_select(Y, 6, ex, "aic"); kb = var_lag_select(Y, 6, ex, "bic")
        Yt, Xv = var_design(Y, ka + 1, ex)
        bg = min(breusch_godfrey(OLS(Yt[:, j], Xv), 4) for j in range(2))
        for c, e, lab in [(1, 0, v + "->ECOM"), (0, 1, "ECOM->" + v)]:
            W, pa, m = ty_wald(Y, ka, 1, c, e, ex)
            pb = ty_bootstrap(Y, ka, 1, c, e, ex, reps=R_TY, seed=100 + i)
            pbic = ty_wald(Y, kb, 1, c, e, ex)[1]
            t7[sname][lab] = dict(k=ka, k_bic=kb, chi2=W, p=pa, p_boot=pb, p_bic=pbic, minBG4=bg, n=m.n)
            log(sname, lab, t7[sname][lab])
res["table7"] = t7

# ======================================================================== 8. structural breaks
log("=== breaks ===")
t8 = {}
d = sample("FULL"); n = len(d); Q = list(d.index)
tt = np.arange(n, dtype=float); Xt = np.column_stack([np.ones(n), tt])
for v in ["ECOM", "lnRET", "lnRET_HIGH", "lnRET_LOW", "lnWAR"]:
    bp = bai_perron(d[v].values, 5, .10); cr = bp_criteria(bp, n)
    mb = min(cr, key=lambda m: cr[m][0]); ml = min(cr, key=lambda m: cr[m][1])
    segs = []
    bks = [0] + bp[mb][1] + [n]
    for a_, b_ in zip(bks[:-1], bks[1:]):
        m = OLS(d[v].values[a_:b_], Xt[a_:b_], hac_lags=nw_lags(b_ - a_))
        segs.append(dict(seg=f"{Q[a_]}-{Q[b_ - 1]}", n=b_ - a_, slope=m.b[1], se=m.se[1], p=m.p[1]))
    ch20 = chow(d[v].values, Xt, Q.index("2020Q2")); ch18 = chow(d[v].values, Xt, Q.index("2018Q4"))
    t8[v] = dict(bic_breaks=[Q[b] for b in bp[mb][1]], lwz_breaks=[Q[b] for b in bp[ml][1]], segments=segs,
                 chow2020Q2=ch20, chow2018Q4=ch18)
    log(v, json.dumps(conv(t8[v])))
res["table8"] = t8

# ======================================================================== 9. wages: composition
log("=== wages ===")
w = {}
for v in ["ECI_RET_R", "AHE_ALL_R", "AHE_PNS_R"]:
    w[v + "_2020Q2_pct"] = 100 * (A.loc["2020Q2", v] / A.loc["2020Q1", v] - 1)
for v in ["ECI_RET", "AHE_ALL", "AHE_PNS"]:
    w[v + "_nominal_2020Q2_pct"] = 100 * (A.loc["2020Q2", v] / A.loc["2020Q1", v] - 1)
g = A.loc["2006Q2":"2025Q3"]
gap = np.diff(np.log(g.AHE_ALL.values) - np.log(g.ECI_RET.values)); dret = np.diff(g.lnRET.values)
w["corr_gap_dRET"] = np.corrcoef(gap, dret)[0, 1]
mgap = OLS(gap, np.column_stack([np.ones(len(gap)), dret]), hac_lags=nw_lags(len(gap)))
w["gap_on_dRET"] = dict(b=mgap.b[1], se=mgap.se[1], p=mgap.p[1], n=mgap.n)
gx = A.loc["2006Q2":"2025Q3"].drop(index=["2020Q2", "2020Q3"])
gap2 = np.diff(np.log(gx.AHE_ALL.values) - np.log(gx.ECI_RET.values)); dret2 = np.diff(gx.lnRET.values)
w["corr_gap_dRET_excl2020"] = np.corrcoef(gap2, dret2)[0, 1]
for v in ["ECI_RET_R", "AHE_PNS_R"]:
    w[v + "_chg_FULL_pct"] = 100 * (dF[v].iloc[-1] / dF[v].iloc[0] - 1)
    w[v + "_chg_PRE_pct"] = 100 * (dP[v].iloc[-1] / dP[v].iloc[0] - 1)
    w[v + "_chg_POST_pct"] = 100 * (dF[v].iloc[-1] / dP[v].iloc[-1] - 1)
w["AHE_ALL_R_chg_2006Q2_2025Q3_pct"] = 100 * (A.loc["2025Q3", "AHE_ALL_R"] / A.loc["2006Q2", "AHE_ALL_R"] - 1)
w["ECI_RET_R_chg_2006Q2_2025Q3_pct"] = 100 * (A.loc["2025Q3", "ECI_RET_R"] / A.loc["2006Q2", "ECI_RET_R"] - 1)
w["ECI_PRIV_R_chg_FULL_pct"] = 100 * (dF.ECI_PRIV_R.iloc[-1] / dF.ECI_PRIV_R.iloc[0] - 1)
res["wages"] = w
log("wages", w)

# ======================================================================== 10. robustness
log("=== robustness ===")
SPECS = {
    "R0 Baseline": {},
    "R1 Single D_COVID (2020Q2-Q4) only": dict(fix=["D_COVID"]),
    "R2 D_COVID and recovery dummy": dict(fix=["D_COVID", "D_REC"]),
    "R3 Impulses only (no recovery dummy)": dict(fix=["I20Q2", "I20Q3", "I20Q4"]),
    "R4 Baseline + stimulus control (dlnDPI)": dict(fix=["I20Q2", "I20Q3", "I20Q4", "D_REC", "dlnDPI"]),
    "R5 Baseline + Amazon wage floor (2018Q4 step)": dict(fix=["I20Q2", "I20Q3", "I20Q4", "D_REC", "D_AMZ"]),
    "R6 Permanent level shift D_POST in long run": dict(extra_x=["D_POST"], fix=["D_REC"]),
    "R7 Real wage omitted": dict(xv=["ECOM", "lnSALES_R", "UNR"]),
    "R8 Wage = real AHE, production workers": dict(xv=["ECOM", "lnSALES_R", "UNR", "lnAHE_PNS_R"]),
    "R9 Output = real GDP": dict(xv=["ECOM", "lnGDP", "UNR", "lnECI_RET_R"]),
    "R10 Output = real disposable income": dict(xv=["ECOM", "lnDPI", "UNR", "lnECI_RET_R"]),
    "R11 Linear trend (Case V)": dict(trend=True),
    "R12 AIC lag selection": dict(crit="aic"),
    "R13 Sample 2000Q1-, wage = AHE prod. workers": dict(start="2000Q1", xv=["ECOM", "lnSALES_R", "UNR", "lnAHE_PNS_R"]),
    "R14 Sample ends 2026Q3": dict(end="2026Q3"),
    "R15 Pre-pandemic 2001Q1-2019Q4": dict(sample="PRE"),
}
rob = {}
for name, s in SPECS.items():
    sname = s.get("sample", "FULL")
    d = sample(sname, s.get("start"), s.get("end"))
    if "dlnDPI" in s.get("fix", []):
        d = d.copy(); d["dlnDPI"] = d["dlnDPI"].fillna(0.0)
    xv = s.get("xv", XR) + s.get("extra_x", [])
    fixc = s.get("fix", FIX[sname])
    ctrl = [c for c in xv if c != "ECOM" and c != "D_POST"]
    row = {}
    for j, dep in enumerate(["lnRET", "lnRET_HIGH", "lnRET_LOW"]):
        y = d[dep].values; X = d[xv].values; f = fixed_mat(d, fixc); tr = s.get("trend", False)
        p, q = select_ardl(y, X, fixed=f, crit=s.get("crit", "bic"), trend=tr)
        a = ARDL(y, X, p, q, fixed=f, trend=tr)
        pv = 2 * stats.t.sf(abs(a.theta[0] / a.se_hac[0]), a.m.df)
        if "extra_x" in s:
            verdict = "-"
        else:
            k = len(xv)
            F0, T0 = simulate_bounds(len(d), p, q, k, fixed=f, reps=R_ROB, orders=[0] * k, seed=31 + j, trend=tr)
            F1, T1 = simulate_bounds(len(d), p, q, k, fixed=f, reps=R_ROB, orders=[1] * k, seed=41 + j, trend=tr)
            f0, f1, c0, c1 = np.quantile(F0, .95), np.quantile(F1, .95), np.quantile(T0, .05), np.quantile(T1, .05)
            verdict = "Coint." if (a.F > f1 and a.t_phi < c1) else ("No" if (a.F < f0 or a.t_phi > c0) else "Incon.")
        dums = [c for c in fixc if c != "dlnDPI"] if fixc else []
        if "extra_x" in s:
            dums = FIX["FULL"]                          # FD for R6 = baseline FD (level shift = 2020Q2 impulse)
        ctrl_fd = ctrl + (["lnDPI"] if "dlnDPI" in fixc else [])
        fd = fd_block(d, dep, ctrl_fd, dums, 4)        # R6: FD unchanged (a level shift is the 2020Q2 impulse)
        row[dep] = dict(order=[p] + list(q), theta=a.theta[0], p=pv, verdict=verdict, phi=a.phi, BG=breusch_godfrey(a.m_ols, 4),
                        n=a.m.n, fd_cum=fd["cum"], fd_p=fd["p"], fd_n=fd["n"])
    rob[name] = row
    log(name, " || ".join(f"{k_}: LR {v_['theta']:+.4f} (p={v_['p']:.3f}) {v_['verdict']} | FD4 {v_['fd_cum']:+.4f} (p={v_['fd_p']:.3f})"
                          for k_, v_ in row.items()))
res["robustness"] = rob

# relative employment robustness (FD, PRE and FULL, with and without controls)
relrob = {}
for sname in ["FULL", "PRE"]:
    d = sample(sname)
    relrob[sname] = {"no_controls": fd_block(d, "lnREL", [], FIX[sname], 4),
                     "UNR_only": fd_block(d, "lnREL", ["UNR"], FIX[sname], 4),
                     "baseline": fd_block(d, "lnREL", CR, FIX[sname], 4),
                     "baseline_L8": fd_block(d, "lnREL", CR, FIX[sname], 8)}
    for k_, v_ in relrob[sname].items():
        log("REL", sname, k_, round(v_["cum"], 4), round(v_["p"], 3))
res["relative_fd_robust"] = relrob

json.dump(conv(res), open(os.path.join(OUT, "results.json"), "w"), indent=1)
open(os.path.join(OUT, "results.txt"), "w").write("\n".join(lines))
log("done")
