"""05_figures_journal.py - Figs 1-5 at final print size (6.5 in wide, 8 pt sans-serif lettering), as vector EPS
and 1200-dpi PNG. Fig 4 is the CUSUM/CUSUMSQ figure and Fig 5 the short-run responses (order of first citation).
Usage: python 05_figures_journal.py [output_folder]   (default ../figures). Run after 01_data.py and 02_analysis.py."""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "figures"); os.makedirs(FIG, exist_ok=True)
A = pd.read_csv(os.path.join(HERE, "..", "data", "quarterly.csv"), index_col=0)
R = json.load(open(os.path.join(HERE, "..", "results", "results.json")))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "ps.fonttype": 42, "pdf.fonttype": 42, "axes.titlelocation": "left",
                     "mathtext.default": "regular"})
W = 6.5
REC = [("2001Q2", "2001Q4"), ("2008Q1", "2009Q2"), ("2020Q1", "2020Q2")]   # NBER recessions, quarterly
d = A.loc["2001Q1":"2025Q3"]
x = np.arange(len(d)); qi = list(d.index)
ticks = [qi.index(f"{y}Q1") for y in range(2001, 2026, 4)]


def shade(ax, q=qi, rec=REC):
    for a, b in rec:
        ax.axvspan(q.index(a) - .5, q.index(b) + .5, color="0.88", lw=0)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".eps"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=1200)
    plt.close(fig)


def years(ax):
    ax.set_xticks(ticks); ax.set_xticklabels([qi[i][:4] for i in ticks])


# ---------------------------------------------------------------- Fig 1
fig, axs = plt.subplots(2, 1, figsize=(W, 6.4), layout="constrained")
ax = axs[0]; shade(ax)
for v, lab, st in [("RET", "Retail trade, total", "-"), ("RET_HIGH", "High-exposure subsectors", "--"),
                   ("RET_LOW", "Low-exposure subsectors", ":"), ("R444", "Building material (444)", "-.")]:
    ax.plot(x, 100 * d[v] / d[v].iloc[0], st, color="k", lw=1.2, label=lab)
years(ax); ax.set_ylabel("Index, 2001Q1 = 100"); ax.set_title("(a)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.09), ncol=2)
ax = axs[1]; shade(ax)
ax.plot(x, d.WAR, "-", color="k", lw=1.2, label="Warehousing and storage (thousands, left)")
ax.set_ylabel("Thousands"); years(ax); ax.set_title("(b)")
ax2 = ax.twinx(); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(True)
ax2.plot(x, d.ECOM, "--", color="0.35", lw=1.2, label="E-commerce share of retail sales (%, right)")
ax2.set_ylabel("Percent")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left")
save(fig, "Fig1")

# ---------------------------------------------------------------- Fig 2: 2007-09 vs 2020
fig, axs = plt.subplots(1, 3, figsize=(W, 2.8), sharey=True, layout="constrained")
for ax, v, letter in zip(axs, ["RET", "RET_HIGH", "RET_LOW"], ["(a)", "(b)", "(c)"]):
    for ep, st, lab in [("GFC", "-", "2007–09 recession"), ("COVID", "--", "2020 recession")]:
        pk = R["stylised"][ep][v]["peak_q"]; i0 = list(A.index).index(pk)
        s = A[v].loc[:"2025Q3"].iloc[i0:i0 + 33]
        ax.plot(np.arange(len(s)), 100 * s.values / s.values[0], st, color="k", lw=1.2, label=f"{lab}")
    ax.axhline(100, color="0.6", lw=.6); ax.set_title(letter); ax.set_xticks(range(0, 33, 8))
axs[0].set_ylabel("Index, reference quarter = 100")
axs[1].set_xlabel("Quarters since reference quarter")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="outside lower center", ncol=2)
save(fig, "Fig2")

# ---------------------------------------------------------------- Fig 3: sales and wages
fig, axs = plt.subplots(2, 1, figsize=(W, 6.2), layout="constrained")
ax = axs[0]; shade(ax)
ax.plot(x, d.EC_R / 1000, "-", color="k", lw=1.2, label="Real e-commerce sales")
ax.plot(x, d.STORE_R / 1000, "--", color="0.35", lw=1.2, label="Real non-e-commerce (store) sales")
ax.set_yscale("log"); ax.set_yticks([10, 30, 100, 300, 1000]); ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}")); ax.set_ylabel("\\$ billion of 2017 per quarter (log scale)"); years(ax); ax.set_title("(a)")
ax.legend(frameon=False)
w = A.loc["2006Q2":"2025Q3"]; xw = np.arange(len(w)); qw = list(w.index)
ax = axs[1]; shade(ax, qw, REC[1:])
for v, st, lab in [("ECI_RET_R", "-", "Employment Cost Index, retail wages and salaries"),
                   ("AHE_ALL_R", "--", "Average hourly earnings, all employees"),
                   ("AHE_PNS_R", ":", "Average hourly earnings, production and nonsupervisory")]:
    ax.plot(xw, 100 * w[v] / w[v].iloc[0], st, color="k", lw=1.2, label=lab)
tw = [qw.index(f"{y}Q1") for y in range(2007, 2026, 3)]
ax.set_xticks(tw); ax.set_xticklabels([qw[i][:4] for i in tw]); ax.set_ylabel("Real, index 2006Q2 = 100")
ax.legend(frameon=False, loc="upper left"); ax.set_title("(b)")
save(fig, "Fig3")

# ---------------------------------------------------------------- Fig 4: CUSUM / CUSUMSQ
fig, axs = plt.subplots(2, 3, figsize=(W, 4.2), layout="constrained")
for j, v in enumerate(["lnRET", "lnRET_HIGH", "lnRET_LOW"]):
    cp = R["table3"]["FULL"][v]["cusum_path"]; xx = np.arange(len(cp["W"]))
    a = axs[0, j]; a.plot(xx, cp["W"], color="k", lw=1); a.plot(xx, cp["band"], "--", color="0.4", lw=.8)
    a.plot(xx, -np.array(cp["band"]), "--", color="0.4", lw=.8); a.set_title(f"({'abc'[j]})")
    cv = R["table3"]["FULL"][v]["cusumsq_cv"]
    a = axs[1, j]; a.plot(xx, cp["S"], color="k", lw=1); a.plot(xx, np.array(cp["line"]) + cv, "--", color="0.4", lw=.8)
    a.plot(xx, np.array(cp["line"]) - cv, "--", color="0.4", lw=.8); a.set_title(f"({'def'[j]})")
    tk = list(range(0, len(xx), 32))
    for a in axs[:, j]:
        a.set_xticks(tk); a.set_xticklabels([cp["q"][i][:4] for i in tk])
axs[0, 0].set_ylabel("CUSUM"); axs[1, 0].set_ylabel("CUSUM of squares")
save(fig, "Fig4")

# ---------------------------------------------------------------- Fig 5: cumulative responses
labs = [("lnRET", "Retail, total"), ("lnRET_HIGH", "Retail, high exposure"), ("lnRET_LOW", "Retail, low exposure"),
        ("lnREL", "High relative to low"), ("lnHRS_PNS", "Retail aggregate hours"), ("lnWAR", "Warehousing"),
        ("lnNET", "Retail + warehousing")]
fig, ax = plt.subplots(figsize=(W, 3.8), layout="constrained")
yy = np.arange(len(labs))[::-1]
for s, mk, off, lab, col, mfc in [("PRE", "o", .15, "2001Q1–2019Q4", "k", "k"),
                                  ("FULL", "s", -.15, "2001Q1–2025Q3", "0.45", "white")]:
    for j, (v, _) in enumerate(labs):
        r = R["table4"][s][v]["L4"]
        ax.plot([100 * r["ci"][0], 100 * r["ci"][1]], [yy[j] + off] * 2, color=col, lw=1.1)
        ax.plot(100 * r["cum"], yy[j] + off, mk, color=col, mfc=mfc, ms=4.5, label=lab if j == 0 else None)
ax.axvline(0, color="0.6", lw=.7)
ax.set_yticks(yy); ax.set_yticklabels([l for _, l in labs])
ax.set_xlabel("Cumulative 4-quarter response, % per percentage point of ECOM")
ax.legend(frameon=False, loc="lower right")
save(fig, "Fig5")
print("figures written to", FIG)
