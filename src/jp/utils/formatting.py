"""
formatting.py

Shared LaTeX-table formatting helpers: significance stars, the main-model
promotion table (format_promotion_table), and generic row/header joiners
used by the IV tables in jp.models.iv.
"""

import pandas as pd

TERM_MAP = {
    "age_c":                "Age",
    "age_sq":                "Age$^2$",
    "C(tenure_bin)[T.3-5]":  "Tenure: 3--5 yrs",
    "C(tenure_bin)[T.6-10]": "Tenure: 6--10 yrs",
    "C(tenure_bin)[T.11-15]":"Tenure: 11--15 yrs",
    "C(tenure_bin)[T.16-20]":"Tenure: 16--20 yrs",
    "C(tenure_bin)[T.20+]":  "Tenure: 20+ yrs",
    "C(gender)[T.Male]":     "Male",
    'C(ethnicity_coarse, Treatment(reference="White"))[T.Black]':    "Black",
    'C(ethnicity_coarse, Treatment(reference="White"))[T.Hispanic]': "Hispanic",
    'C(ethnicity_coarse, Treatment(reference="White"))[T.Asian]':    "Asian",
    "copartisan":            "Copartisan president",
    "LS_p":                  "Elite Law School",
    "C_p":                   "Elite Clerkship",
    "C(aba_rating_ord, Treatment(reference=1))[T.0.0]": "ABA Rating = 0",
    "C(aba_rating_ord, Treatment(reference=1))[T.2.0]": "ABA Rating = 2",
    "reversal_rate_cum_eb":            "Reversal Rate",
    "avg_centrality_cum":              "Citation Centrality",
    "log_pub_rate_avg":                "Publication Intensity",
    "avg_log_length_y":                "Opinion Length",
    "government_support_rate_cum_eb":  "Government Support Rate",
    "company_favorism_rate_cum_eb":    "Company Favoritism Rate",
    "Intercept":             "Constant",
}

PANELS = [
    ("Panel A: Career Timing and Demographics", [
        "age_c", "age_sq",
        "C(tenure_bin)[T.3-5]", "C(tenure_bin)[T.6-10]", "C(tenure_bin)[T.11-15]",
        "C(tenure_bin)[T.16-20]", "C(tenure_bin)[T.20+]",
        "C(gender)[T.Male]",
        'C(ethnicity_coarse, Treatment(reference="White"))[T.Black]',
        'C(ethnicity_coarse, Treatment(reference="White"))[T.Hispanic]',
        'C(ethnicity_coarse, Treatment(reference="White"))[T.Asian]',
    ]),
    ("Panel B: Political Alignment and Elite Credentials", [
        "copartisan", "LS_p", "C_p",
        "C(aba_rating_ord, Treatment(reference=1))[T.0.0]",
        "C(aba_rating_ord, Treatment(reference=1))[T.2.0]",
    ]),
    ("Panel C: Performance and Decision Behavior", [
        "reversal_rate_cum_eb", "avg_centrality_cum", "log_pub_rate_avg",
        "avg_log_length_y", "government_support_rate_cum_eb", "company_favorism_rate_cum_eb",
    ]),
    ("Panel D: Baseline Hazard", ["Intercept"]),
]

def star(p):
    """Significance stars as a LaTeX \\sym{} macro (for format_promotion_table)."""
    if p < 0.001: return r"\sym{***}"
    if p < 0.01:  return r"\sym{**}"
    if p < 0.05:  return r"\sym{*}"
    return ""

def format_promotion_table(tidy: pd.DataFrame, n_obs: int, n_judges: int) -> str:
    """Render the main discrete-time hazard model's tidy coefficients as the
    full booktabs LaTeX promotion table (grouped into the panels in PANELS)."""
    t = tidy.set_index("term")

    lines = [
        r"\begin{table}[!htbp]",
        r"    \centering",
        r"    \caption{Determinants of Judicial Promotion: Discrete-Time Hazard Estimates}",
        r"    \label{tab:promotion_models}",
        r"    \small",
        r"    \setlength{\tabcolsep}{6pt}",
        r"    \begin{tabular}{l S[table-format=-1.3] r}",
        r"    \toprule",
        r"    & {Coef.} & {(SE)} \\",
        r"    \hline",
    ]

    for panel_name, terms in PANELS:
        lines.append(r"    \addlinespace[0.3em]")
        lines.append(rf"    \multicolumn{{3}}{{l}}{{\textit{{{panel_name}}}}} \\")
        lines.append(r"    \midrule")
        for term in terms:
            if term not in t.index:
                continue
            row   = t.loc[term]
            label = TERM_MAP.get(term, term)
            lines.append(f"    {label} & {row['coef']:.3f}{star(row['p'])} & ({row['se']:.3f}) \\\\")

    lines += [
        r"    \midrule",
        r"    Circuit FE",
        r"        & \multicolumn{1}{c}{Yes} \\",
        r"    Era FE",
        r"        & \multicolumn{1}{c}{Yes} \\",
        r"    Observations",
        rf"        & \multicolumn{{1}}{{c}}{{{n_obs:,}}} \\",
        r"    Judges",
        rf"        & \multicolumn{{1}}{{c}}{{{n_judges:,}}} \\",
        r"    \bottomrule",
        r"    \end{tabular}",
        r"    \vspace{0.3em}",
        r"    \begin{flushleft}",
        r"    \footnotesize",
        r"    Notes:",
        r"    Entries are log-odds coefficients from a discrete-time hazard model of promotion from U.S. district courts to courts of appeals.",
        r"    Standard errors are clustered at the judge level.",
        r"    The omitted tenure category is 0--2 years.",
        r"    Female judges and White judges are the omitted demographic categories.",
        r"    An ABA rating of one is the omitted category for ABA ratings.",
        r"    All specifications include appointment-cohort and circuit fixed effects.",
        r"    $^{*} p<0.05$, $^{**} p<0.01$, $^{***} p<0.001$.",
        r"    \end{flushleft}",
        r"\end{table}",
    ]
    return "\n".join(lines)

def stars(p: float) -> str:
    """Bare significance stars ("***"/"**"/"*"/"") based on p-value."""
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return ""

def join_coef_row(results: dict, cols: list, coef_key: str, p_key: str) -> str:
    """One row of coefficients-with-stars, one cell per column label in `cols`."""
    return " & ".join(f"{results[c][coef_key]:.4f}{stars(results[c][p_key])}" for c in cols)


def join_se_row(results: dict, cols: list, se_key: str) -> str:
    """One row of parenthesized standard errors, one cell per column."""
    return " & ".join(f"({results[c][se_key]:.4f})" for c in cols)


def join_scalar_row(results: dict, cols: list, key: str, fmt_str: str) -> str:
    """One row of arbitrary scalars (F-stats, N, R^2, ...), one cell per column."""
    return " & ".join(fmt_str.format(results[c][key]) for c in cols)


def table_header(cols: list) -> str:
    """'(1) Min IV & (2) Mean IV & (3) Max IV' style column header."""
    return " & ".join(f"({i+1}) {c}" for i, c in enumerate(cols))