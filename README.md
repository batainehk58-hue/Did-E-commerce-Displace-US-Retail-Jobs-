# Replication package

**Article:** Did E-commerce Displace US Retail Jobs? National Evidence from Two Recessions, Retail Formats and Warehousing, 2001–2025

**Author:** Khaled Batayneh, Department of Economics, Faculty of Business, The Hashemite University, P.O. Box 330127, Zarqa 13133, Jordan. E-mail: kbatayneh@hu.edu.jo

Every estimate, table and figure in the article and in its supplementary tables is produced by the code below from the files in `data/raw/`.

This version replaces the earlier one. `Replication_Code.zip` in the repository root belongs to a previous version of the study and does not reproduce the current results.

## Folders

| Folder | Contents |
|---|---|
| `data/raw/` | Source files as retrieved on 8 December 2026: BLS Public Data API extracts (`bls_emp.json`, `bls_hrs.json`, `bls_eci.json`), the Census Quarterly Retail E-Commerce report (`tsadjustedsales.xlsx`, release of 19 November 2026; `supptsnotadjustedsales.xlsx`, supplemental Table 3) and the BEA NIPA extract (`bea_nipa_extract.csv`) |
| `data/` | `quarterly.csv` (analysis data set, 2000Q1–2026Q3) and `series_ids.json` |
| `code/` | Scripts and modules |
| `results/` | `results.json` (all estimates), readable logs and `validation.json` |

## Running the code

From the `code/` folder:

```
python 01_data.py             # raw files -> data/quarterly.csv
python 00_validate.py         # hand-coded estimators against published critical values (Table S1)
python 02_analysis.py         # all estimates -> results/results.json (simulated bounds and bootstraps; slow)
python make_tables.py         # Tables 1-8 and S1-S8 -> tables_all.docx
python 05_figures_journal.py  # Figs. 1-5 -> figures/
```

All simulations and bootstraps use fixed seeds.

## Modules

* `econ.py`: estimators (OLS with Newey-West standard errors, unit-root tests, ARDL and conditional ECM with simulated finite-sample bounds, delta-method and bootstrap inference, CUSUM and CUSUMSQ, Bai-Perron breaks, Toda-Yamamoto tests).
* `tables.py`: builds every table from `results.json`.
* `docxkit.py`, `springer.py`: document formatting helpers.

## Software

Python 3.10.11 with numpy 1.23.5, scipy 1.15.3, pandas 2.3.3, statsmodels 0.14.6 (MacKinnon critical values and validation checks only), matplotlib 3.10.9, openpyxl 3.1.5 and python-docx 1.2.0.

## Notes

* The baseline sample is 2001Q1–2025Q3. BLS did not collect October 2025 CPI and household-survey data during the 2025 lapse in appropriations, so the 2025Q4 averages cover two months only. Specification R14 extends the sample to 2026Q3.
* Retail subsector employment uses the CES NAICS 2022 basis, under which the nine subsectors sum to total retail trade.
