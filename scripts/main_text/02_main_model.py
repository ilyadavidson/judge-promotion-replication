"""
02_main_model.py

Fits the discrete-time hazard model (GLM logit) with clustered SEs.

Input:
- data/panel_hazard.parquet

Outputs:
- output/tables/main_text/t2_main_model.csv   (term, coef, se, p, stars)
- output/tables/main_text/t2_main_model.tex   (LaTeX table rows: coef + (se))
"""

import pandas               as pd
from pathlib                import Path
from jp.models.hazard       import fit_hazard_glm
from jp.models.hazard_frame import prepare_model_frame
from jp.utils.formatting    import format_promotion_table

PANEL_PATH      = Path("data/panel_hazard.parquet")
OUT_DIR         = Path("output/tables/main_text")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def extract_tidy(res):
    """Tidy a statsmodels GLM result into a term/coef/se/p DataFrame."""
    summ = res.summary2().tables[1]
    return pd.DataFrame({
        "term":     summ.index,
        "coef":     summ["Coef."],
        "se":       summ["Std.Err."],
        "p":        summ["P>|z|"],
    })

def main():
    """Fit the main promotion model and write t2_main_model.csv/.tex."""
    panel   = pd.read_parquet(PANEL_PATH)
    df      = prepare_model_frame(panel, standardize=True, iv=False)

    model_col1 = """
        event ~ C(era10) + C(circuit)
            + age_c + age_sq + C(tenure_bin)
            + C(gender)
            + C(ethnicity_coarse, Treatment(reference="White"))
            + C(aba_rating_ord, Treatment(reference=1))
            + pres_party
            + copartisan
            + LS_p + C_p
            + reversal_rate_cum_eb
            + log_pub_rate_avg
            + avg_log_length_y
            + avg_centrality_cum
            + government_support_rate_cum_eb
            + company_favorism_rate_cum_eb
    """

    res = fit_hazard_glm(df, model_col1)
    tidy = extract_tidy(res)
    tidy.to_csv(OUT_DIR / "t2_main_model.csv", index=False)

    n_obs    = int(res.nobs)
    n_judges = df["judge_id"].nunique()
    latex    = format_promotion_table(tidy, n_obs, n_judges)
    (OUT_DIR / "t2_main_model.tex").write_text(latex)

if __name__ == "__main__":
    main()