"""
01_descriptives.py

Creates Table 1-style descriptive statistics from the hazard panel.
Uses prepare_model_frame(standardize=False) so the reported values are in
natural units, not z-scores.

Input:
- data/panel_hazard.parquet

Output:
- output/tables/main_text/t1_descriptives.tex
"""

import  pandas                    as     pd
from    pathlib                   import Path
from    jp.models.hazard_frame    import prepare_model_frame

PANEL_PATH  = Path("data/panel_hazard.parquet")
OUT_PATH    = Path("output/tables/main_text/t1_descriptives.tex")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

def main():
    """Compute Table 1 descriptive statistics and write the LaTeX table to OUT_PATH."""
    panel           = pd.read_parquet(PANEL_PATH)
    df              = prepare_model_frame(panel, standardize=False, iv=False)

    # Panel A: Overview
    ###############################################################
    n_judge_years   = df.shape[0]
    n_judges        = df["judge_id"].nunique()
    n_promotions    = int(df["event"].sum())
    annual_rate     = n_promotions / n_judge_years

    # Panel B: Distribution
    ################################################################
    cont_vars = [
        "age",
        "copartisan",
        "LS_p",
        "C_p",
        "aba_rating_ord",
        "reversal_rate_cum", # not eb smoothed
        "avg_centrality_cum (x1e7)", # show the multiplied by 1e7 version
        "pub_rate_avg",
        "avg_log_length_y",
        "government_support_rate_cum",
        "company_favorism_rate_cum",
    ]

    summary = (
        df[cont_vars]
        .describe(percentiles=[0.25, 0.5, 0.75])
        .loc[["mean", "min", "25%", "50%", "75%", "max"]]
        .T
        .rename(columns={"25%": "p25", "50%": "median", "75%": "p75"})
        .round(3)
    )

    # Build Table
    #################################################################
    latex = []

    latex.append("\\begin{tabular}{lrrrrrr}")
    latex.append("\\toprule")
    latex.append("& Mean & Min & 25th pctl. & Median & 75th pctl. & Max \\\\")
    latex.append("\\midrule")

    for var, row in summary.iterrows():
        latex.append(
            f"{var} & "
            f"{row['mean']:.3f} & "
            f"{row['min']:.3f} & "
            f"{row['p25']:.3f} & "
            f"{row['median']:.3f} & "
            f"{row['p75']:.3f} & "
            f"{row['max']:.3f} \\\\"
        )

    latex.append("\\bottomrule")
    latex.append("\\end{tabular}")
    latex.append("")
    latex.append("% Panel A numbers")
    latex.append(f"% Judge-years: {n_judge_years}")
    latex.append(f"% Judges: {n_judges}")
    latex.append(f"% Promotions (events): {n_promotions}")
    latex.append(f"% Annual promotion rate: {annual_rate:.4f}")

    OUT_PATH.write_text("\n".join(latex))

    print(f"Wrote descriptives to: {OUT_PATH}")

if __name__ == "__main__":
    main()