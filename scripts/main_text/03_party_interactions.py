"""
03_party_interactions.py

Fits the discrete-time hazard model with party-conditional interactions
(GLM logit) with judge-clustered SEs.

This script is for Table 2, Column (2).

Input:
- data/panel_hazard.parquet

Outputs:
- output/tables/main_text/t3_party_interactions.csv   (term, coef/se/p by party + diff)
- output/tables/main_text/t3_party_interactions.tex   (LaTeX table rows)
"""

from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats

from jp.models.hazard import fit_hazard_glm
from jp.models.hazard_frame import prepare_model_frame
from jp.utils.formatting import stars

PANEL_PATH = Path("data/panel_hazard.parquet")
OUT_DIR = Path("output/tables/main_text")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def compute_combined_effect_se(model, main_var, interaction_var):
    """
    Compute SE for β_main + β_interaction using delta method.
    
    Var(β1 + β2) = Var(β1) + Var(β2) + 2*Cov(β1, β2)
    """
    vcov = model.cov_params()
    
    var_main = vcov.loc[main_var, main_var]
    var_int = vcov.loc[interaction_var, interaction_var]
    cov_main_int = vcov.loc[main_var, interaction_var]
    
    var_total = var_main + var_int + 2 * cov_main_int
    se_total = np.sqrt(var_total)
    
    return se_total

def extract_tidy(res) -> pd.DataFrame:
    """Tidy a statsmodels GLM result into a term/coef/se/p DataFrame."""
    summ = res.summary2().tables[1]
    return pd.DataFrame(
        {
            "term": summ.index,
            "coef": summ["Coef."],
            "se": summ["Std.Err."],
            "p": summ["P>|z|"],
        }
    )

def main():
    """Fit the party-interaction model and write t3_party_interactions.csv/.tex."""
    panel = pd.read_parquet(PANEL_PATH)
    df = prepare_model_frame(panel, standardize=True, iv=False)

    # Table 2, Column (2): Party-conditional model
    model_col2 = """
        event ~ C(era10) + C(circuit)
            + age_c + age_sq + C(tenure_bin)
            + C(gender)
            + C(ethnicity_coarse, Treatment(reference="White"))
            + C(aba_rating_ord, Treatment(reference=1))
            + pres_party
            + copartisan
            + LS_p + C_p
            + reversal_rate_cum_eb
            + avg_centrality_cum
            + log_pub_rate_avg
            + avg_log_length_y
            + government_support_rate_cum_eb
            + company_favorism_rate_cum_eb
            + pres_party:reversal_rate_cum_eb
            + pres_party:avg_centrality_cum
            + pres_party:government_support_rate_cum_eb
            + pres_party:company_favorism_rate_cum_eb
    """

    res = fit_hazard_glm(df, model_col2)
    tidy = extract_tidy(res)

    # Get main effects (Democrats) and interactions
    variables = {
        'Reversal Rate': 'reversal_rate_cum_eb',
        'Citation Centrality': 'avg_centrality_cum',
        'Government Support Rate': 'government_support_rate_cum_eb',
        'Company Favorism Rate': 'company_favorism_rate_cum_eb'
    }

    rows = []

    for label, var in variables.items():
        # Democrat effect (main effect, pres_party = 0)
        dem_coef = res.params[var]
        dem_se = res.bse[var]
        dem_pval = res.pvalues[var]
        
        # Interaction term (Republican - Democrat difference)
        interaction_var = f'pres_party[T.Republican]:{var}'
        diff_coef = res.params[interaction_var]
        diff_se = res.bse[interaction_var]
        diff_pval = res.pvalues[interaction_var]
        
        # Republican total effect (main + interaction)
        rep_coef = dem_coef + diff_coef
        rep_se = compute_combined_effect_se(res, var, interaction_var)
        rep_t = rep_coef / rep_se
        rep_pval = 2 * (1 - stats.norm.cdf(abs(rep_t)))
        
        rows.append({
            'variable': label,
            'dem_coef': dem_coef,
            'dem_se': dem_se,
            'dem_pval': dem_pval,
            'dem_stars': stars(dem_pval),
            'rep_coef': rep_coef,
            'rep_se': rep_se,
            'rep_pval': rep_pval,
            'rep_stars': stars(rep_pval),
            'diff_coef': diff_coef,
            'diff_se': diff_se,
            'diff_pval': diff_pval,
            'diff_stars': stars(diff_pval)
        })

    # Create DataFrame
    table = pd.DataFrame(rows)

    table.to_csv(OUT_DIR / "t3_party_interactions.csv", index=False)
    print(f"Wrote: {OUT_DIR / 't3_party_interactions.csv'}")

    # Build LaTeX table rows
    latex_lines = []
    for _, row in table.iterrows():
        latex_lines.append(
            f"{row['variable']:25} & {row['dem_coef']:.3f}\\sym{{{row['dem_stars']}}} & "
            f"{row['rep_coef']:.3f}\\sym{{{row['rep_stars']}}} & "
            f"{row['diff_coef']:.3f}\\sym{{{row['diff_stars']}}} \\\\"
        )
        latex_lines.append(
            f"{'':25} & ({row['dem_se']:.3f}) & ({row['rep_se']:.3f}) & ({row['diff_se']:.3f}) \\\\"
        )

    latex = "\n".join(latex_lines)
    (OUT_DIR / "t3_party_interactions.tex").write_text(latex)
    print(f"Wrote: {OUT_DIR / 't3_party_interactions.tex'}")


if __name__ == "__main__":
    main()