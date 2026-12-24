"""Convert ../draft.md to paper.tex (pandoc body + fixed preamble + manual natbib bibliography)."""
import re, subprocess, pathlib

here = pathlib.Path(__file__).parent
s = (here.parent / "draft.md").read_text()
body, refs = s.split("\n## References\n")
body = body.split("\n## Abstract\n", 1)[1]
abstract, rest = body.split("\n## 1. Introduction\n", 1)
rest = "## 1. Introduction\n" + rest
rest = re.sub(
    r"!\[[^\]]*\]\(\.\./results/paper1_figure1\.png\)\n\n\*\*Figure 1\.\*\* (.*?)\n",
    lambda m: "![ " + m.group(1) + "](figure1.png){width=100%}\n",
    rest, flags=re.S,
)
# pandoc needs a blank line before a list that directly follows a paragraph line
_out = []
for _l in rest.split("\n"):
    if _l.startswith("- ") and _out and _out[-1].strip() and not _out[-1].startswith("- ") and not _out[-1].startswith("  "):
        _out.append("")
    _out.append(_l)
rest = "\n".join(_out)


def conv(text):
    text = text.replace("δ*", "δ\\*")
    return subprocess.run(
        ["pandoc", "-f", "markdown+pipe_tables-smart", "-t", "latex", "--wrap=preserve", "--shift-heading-level-by=-1"],
        input=text, capture_output=True, text=True, check=True,
    ).stdout


def esc(t):
    t = t.replace("&", r"\&").replace("%", r"\%")
    return re.sub(r"(?<!\\)_", r"\_", t)


def bibitem(i, t):
    m = re.search(r"https?://\S+", t)
    url = None
    if m:
        url = m.group(0).rstrip(".")
        t = t.replace(m.group(0), "@@URL@@")
    t = esc(t)
    if url:
        t = t.replace("@@URL@@", r"\url{" + url + "}.")
    return r"\bibitem{r%d} %s" % (i, t)


items = [l[2:].strip() for l in refs.strip().split("\n") if l.startswith("- ")]
bib = "\\begin{thebibliography}{99}\n" + "\n".join(bibitem(i, t) for i, t in enumerate(items)) + "\n\\end{thebibliography}\n"

head = r"""\documentclass[11pt]{article}
\usepackage[a4paper,margin=2.5cm]{geometry}
\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}\usepackage{lmodern}
\usepackage{amsmath,amssymb,textcomp}
\usepackage{booktabs,longtable,array,calc,graphicx,float}
\usepackage[numbers]{natbib}
\usepackage{url}\usepackage[colorlinks=true,urlcolor=blue,citecolor=blue,linkcolor=blue]{hyperref}
\usepackage{microtype}
\setkeys{Gin}{keepaspectratio}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\emergencystretch=3em\setlength{\parskip}{0.5em}\setlength{\parindent}{0pt}
\usepackage{newunicodechar}
\newunicodechar{°}{\ensuremath{^\circ}}\newunicodechar{δ}{\ensuremath{\delta}}
\newunicodechar{η}{\ensuremath{\eta}}\newunicodechar{×}{\ensuremath{\times}}
\newunicodechar{−}{\ensuremath{-}}\newunicodechar{≤}{\ensuremath{\le}}
\newunicodechar{≥}{\ensuremath{\ge}}\newunicodechar{…}{\ldots}
\newunicodechar{→}{\ensuremath{\rightarrow}}
\title{Do artificial extrapolation tests predict performance at record heat and cold? A pre-registered check on 12 US grid operators}
\author{Mohammed Muzammil\\Lords Institute of Engineering and Technology, Hyderabad\\\texttt{mohdmuzammil.dev@gmail.com}}
\date{Preprint, version 3.11, 24 December 2026. Not peer reviewed.}
\begin{document}
\maketitle
\begin{abstract}
"""
(here / "paper.tex").write_text(
    head + conv(abstract) + "\\end{abstract}\n" + conv(rest).replace("\\section{","\\section*{").replace("\\subsection{","\\subsection*{") + "\n" + bib + "\n\\end{document}\n"
)
print("wrote paper.tex", len(items), "references")
