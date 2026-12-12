"""make_tables.py - writes Tables 1-8 of the article and Tables S1-S8 of Online Resource 1 to ../tables_all.docx
from results/results.json and results/validation.json. Run after 00_validate.py and 02_analysis.py."""
import os, json
import springer
springer.patch()
import docxkit as K
import tables as TB

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R = json.load(open(os.path.join(ROOT, "results", "results.json")))
V = json.load(open(os.path.join(ROOT, "results", "validation.json")))
specs = [f(R) for f in (TB.table_descriptives, TB.table_recessions, TB.table_unitroots, TB.table_ardl, TB.table_fd,
                        TB.table_tost, TB.table_channels, TB.table_sectors)]
specs += [TB.table_S_validation(V)] + [f(R) for f in (TB.table_S_unitroots, TB.table_S_subsectors, TB.table_S_robust,
                                                      TB.table_S_ty, TB.table_S_breaks, TB.table_S_wages, TB.table_S_ecom)]
d = K.new_doc()
for title, header, rows, notes, panel_rows, _ in specs:
    K.table(d, title, header, rows, notes=notes, panel_rows=panel_rows, source=None)
d.save(os.path.join(ROOT, "tables_all.docx"))
print("tables written")
