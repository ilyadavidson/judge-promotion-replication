"""
06_cgp_replication.py

Replicates CGP's Table 2: compares reversal rate, citation impact, and
publications per year between promoted and non-promoted judges in the
CGP-era subset (2001-2012), via a mean/median comparison (t-test +
Wilcoxon rank-sum) -- no regression, matching their method.

Input:
- data/panel_hazard.parquet

Output:
- output/tables/appendix/tableA_cgp_rep.csv
- output/tables/appendix/tableA_cgp_rep.tex
"""

import pandas as pd
from pathlib import Path
from jp.models.hazard_frame import prepare_model_frame
from jp.utils.group_compare import compare_groups, group_comparison_table, group_comparison_frame

PANEL_PATH = Path("data/panel_hazard.parquet")
OUT_DIR    = Path("output/tables/appendix")
OUT_DIR.mkdir(parents=True, exist_ok=True)

VARIABLES = [
    ("Citation impact (cum.)", "citation_impact_cum"),
]

def main():
    """Build the CGP-style group-comparison table and write it to CSV + LaTeX."""
    panel   = pd.read_parquet(PANEL_PATH)
    # CGP compares raw means/medians (not regression coefficients), so the
    # comparison variables must stay in their natural units, not z-scores.
    df_full = prepare_model_frame(panel, standardize=False, iv=False)

    df = df_full[(df_full["year"] >= 2001) & (df_full["year"] <= 2012)].copy()

    # Collapse to one row per judge (last observed year in the window) so each
    # judge contributes once, matching CGP's judge-level cross-section.
    df = df.sort_values("year").groupby("judge_id").tail(1)

    # CGP's exact design: judges active in 2001, measures counted only in
    # 2001-2002 (a fixed calendar window). Citation impact has no
    # non-cumulative yearly column in this panel, so it uses the cumulative
    # (last-observed-year) version above instead.
    active_2001  = set(df_full.loc[df_full["year"] == 2001, "judge_id"])
    promoted_ids = set(df.loc[(df["judge_id"].isin(active_2001)) & (df["event"] == 1), "judge_id"])
    nonpromoted_ids = active_2001 - promoted_ids

    window_0102 = df_full[df_full["year"].isin([2001, 2002])]

    pub_0102 = window_0102.groupby("judge_id")["opinions_y"].sum()

    rev_0102 = window_0102.groupby("judge_id")[["reversed_cases_y", "appealed_cases_y"]].sum()
    rev_0102 = rev_0102[rev_0102["appealed_cases_y"] > 0]
    rev_0102 = rev_0102["reversed_cases_y"] / rev_0102["appealed_cases_y"]

    rows = []
    for label, series in [
        ("Reversal rate (CGP window, 2001--2002)", rev_0102),
        ("Publications per year (CGP window, 2001--2002)", pub_0102),
    ]:
        rows.append(compare_groups(
            label,
            series.reindex(list(nonpromoted_ids)).dropna(),
            series.reindex(list(promoted_ids)).dropna(),
        ))

    for label, col in VARIABLES:
        sub = df[["event", col]].dropna()
        rows.append(compare_groups(
            label,
            sub.loc[sub["event"] == 0, col],
            sub.loc[sub["event"] == 1, col],
        ))

    result = group_comparison_frame(rows)
    print(result.to_string(index=False))
    result.to_csv(OUT_DIR / "tableA_cgp_rep.csv", index=False)

    latex = group_comparison_table(
        rows,
        caption="Comparison of Promoted and Nonpromoted District Judges (CGP-Era, 2001--2012)",
        label="tab:cgp_rep",
        group_a_name="Nonpromoted Judges",
        group_b_name="Promoted Judges",
        note=(
            r"The difference in means is calculated using a $t$-test; the difference in medians is "
            r"calculated using a Wilcoxon rank-sum test. Reversal rate and publications use CGP's exact "
            r"measurement design (judges active in 2001; measures counted only in 2001--2002); citation "
            r"impact has no non-cumulative yearly measure in our data and uses each judge's most recently "
            r"observed cumulative value instead."
        ),
    )

    print()
    print(latex)
    (OUT_DIR / "tableA_cgp_rep.tex").write_text(latex)

if __name__ == "__main__":
    main()
