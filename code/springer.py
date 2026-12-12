"""springer.py - converts table/figure numbering and author-year citations to the Springer style used by
Empirical Economics, and patches docxkit so that every paragraph and table cell is converted when written."""
import re
import docxkit

ROMAN = {"I": "1", "II": "2", "III": "3", "IV": "4", "V": "5", "VI": "6", "VII": "7", "VIII": "8"}
# figures are renumbered so that they are first cited in numerical order (the CUSUM figure is cited first)
FIGMAP = {"1": "1", "2": "2", "3": "3", "4": "5", "5": "4"}
_R = r"(?:VIII|VII|VI|IV|V|III|II|I|S\d)"
_TAB = re.compile(r"\b(Tables?) (" + _R + r"(?:(?:, | and |–)" + _R + r")*)(?![A-Za-z])")
_FIG = re.compile(r"\bFigure(s?) ([1-5])(?![0-9])")
_CIT = re.compile(r"(?<=[A-Za-zçé\.])(?<!\d[ab]), (?=(?:19|20)\d\d[ab]?(?![\d–\-Q]))")


def convert(text):
    text = _TAB.sub(lambda m: m.group(1) + " " + re.sub(r"\b(VIII|VII|VI|IV|V|III|II|I)\b",
                                                        lambda r: ROMAN[r.group(1)], m.group(2)), text)
    text = _FIG.sub(lambda m: ("Figs. " if m.group(1) else "Fig. ") + FIGMAP[m.group(2)], text)
    return _CIT.sub(" ", text)


_tidy = docxkit.tidy


def patch():
    docxkit.tidy = lambda t: convert(_tidy(t))
