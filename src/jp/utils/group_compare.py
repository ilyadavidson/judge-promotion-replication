"""
group_compare.py

Shared helper for two-group comparison tables (CGP-style): N/Mean/Median for
each group plus difference-in-means (t-test) and difference-in-medians
(Wilcoxon rank-sum) p-values, rendered as a resizeboxed booktabs LaTeX table.
"""

import pandas as pd
from scipy import stats


def fmt(x, decimals=4):
    """Format a number to `decimals` places, dropping the leading 0 before the point."""
    s = f"{x:.{decimals}f}"
    if s.startswith("-0."):
        return "-." + s[3:]
    if s.startswith("0."):
        return "." + s[2:]
    return s


def compare_groups(label: str, group_a: pd.Series, group_b: pd.Series) -> dict:
    """Compare two samples on N/mean/median plus diff-in-means and diff-in-medians p-values."""
    return {
        "variable":       label,
        "n_a":            len(group_a),
        "mean_a":         group_a.mean(),
        "median_a":       group_a.median(),
        "n_b":            len(group_b),
        "mean_b":         group_b.mean(),
        "median_b":       group_b.median(),
        "diff_means_p":   stats.ttest_ind(group_a, group_b, equal_var=False).pvalue,
        "diff_medians_p": stats.mannwhitneyu(group_a, group_b, alternative="two-sided").pvalue,
    }


def group_comparison_table(
    rows: list,
    caption: str,
    label: str,
    group_a_name: str = "Group A",
    group_b_name: str = "Group B",
    note: str = (
        "The difference in means is calculated using a $t$-test; the difference "
        "in medians is calculated using a Wilcoxon rank-sum test."
    ),
) -> str:
    """Render `compare_groups` rows as a resizeboxed booktabs LaTeX table."""
    latex_rows = [
        f"{r['variable']} & {r['n_a']:,} & {fmt(r['mean_a'])} & {fmt(r['median_a'])}"
        f" & {r['n_b']:,} & {fmt(r['mean_b'])} & {fmt(r['median_b'])}"
        f" & {fmt(r['diff_means_p'])} & {fmt(r['diff_medians_p'])} \\\\"
        for r in rows
    ]
    return "\n".join([
        r"\begin{table}[H]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccc ccc cc}",
        r"\toprule",
        rf" & \multicolumn{{3}}{{c}}{{{group_a_name}}} & \multicolumn{{3}}{{c}}{{{group_b_name}}}"
        r" & Difference in Means & Difference in Medians \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"Variable & $N$ & Mean & Median & $N$ & Mean & Median & ($p$-Value) & ($p$-Value) \\",
        r"\midrule",
        *latex_rows,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\begin{minipage}{\linewidth}",
        r"\small",
        f"Note. {note}",
        r"\end{minipage}",
        r"\end{table}",
    ])


def group_comparison_frame(rows: list) -> pd.DataFrame:
    """Tidy DataFrame version of `compare_groups` rows, for CSV output / inspection."""
    return pd.DataFrame(rows)
