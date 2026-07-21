"""
04_elite_mechanisms.py

Fits the tenure x elite-credential interaction model (Table 4, main text)
plus a reproduction of Appendix tables for elite-credential mechanisms:

C.6 Early-career behavior and elite credentials (OLS, clustered SEs)
C.7 Promotion effects within elite subsample (hazard GLM logit, clustered SEs)
    -- elite subsample = LS_p==1 or top ABA rating
C.7b Same as C.7, but elite subsample = LS_p==1 or C_p==1 (at least one elite
    credential), kept separate so the original C.7 table is untouched
C.8 Elite credential coefficients with and without citation centrality (hazard GLM logit)

Input:
- data/panel_hazard.parquet

Outputs (writes BOTH .csv and .tex):
- output/tables/main_text/t4_tenure_elite.{csv,tex}
- output/tables/appendix/A_c6_early_career_behavior.{csv,tex}
- output/tables/appendix/A_c7_within_elite.{csv,tex}
- output/tables/appendix/A_c7_subsample_elite.{csv,tex}
- output/tables/appendix/A_c8_centrality_effect.{csv,tex}
"""

import pandas               as pd

from pathlib                import Path
from jp.models.hazard_frame import prepare_model_frame
from jp.models.hazard       import fit_hazard_glm
from jp.utils.model_output  import extract_tidy, write_csv_and_tex
from jp.utils.regression    import fit_ols_cluster

PANEL_PATH      = Path("data/panel_hazard.parquet")
OUT_DIR_MAIN    = Path("output/tables/main_text")
OUT_DIR         = Path("output/tables/appendix")
OUT_DIR_MAIN.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Table 4: Tenure interactions + placebo
##########################################################################
def tenure_interactions(df: pd.DataFrame):
    """
    Produces: Clerkship x tenure interactions and law-school placebo interactions.
    """
    base = """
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

    f_cp    = base + "\n + C(tenure_bin):C_p"
    f_ls    = base + "\n + C(tenure_bin):LS_p"

    res_cp  = fit_hazard_glm(df, f_cp)
    res_ls  = fit_hazard_glm(df, f_ls)

    t_cp    = extract_tidy(res_cp)
    t_ls    = extract_tidy(res_ls)

    # Keep baseline elite credential + tenure interactions only
    keep_terms_cp   = ["C_p"] + [t for t in t_cp["term"] if "C(tenure_bin)" in t and ":C_p" in t]
    keep_terms_ls   = ["LS_p"] + [t for t in t_ls["term"] if "C(tenure_bin)" in t and ":LS_p" in t]

    t_cp            = t_cp[t_cp["term"].isin(keep_terms_cp)].copy()
    t_ls            = t_ls[t_ls["term"].isin(keep_terms_ls)].copy()

    def nice_term(term: str, which: str) -> str:
        # baseline
        if which == "cp" and term == "C_p":
            return "Elite credential (baseline)"
        if which == "ls" and term == "LS_p":
            return "Elite credential (baseline)"

        # interaction labels
        # term example: C(tenure_bin)[T.3-5]:C_p
        if "C(tenure_bin)" in term:
            # extract the bin part inside [T....]
            try:
                bin_part = term.split("[T.")[1].split("]")[0]
            except Exception:
                bin_part = term
            return f"$\\times$ Tenure {bin_part} years"
        return term

    t_cp["row_label"] = t_cp["term"].apply(lambda s: nice_term(s, "cp"))
    t_ls["row_label"] = t_ls["term"].apply(lambda s: nice_term(s, "ls"))

    # Formating
    for t in (t_cp, t_ls):
        t["coef_fmt"] = t.apply(lambda r: f'{r["coef"]:.2f}{r["stars"]}', axis=1)
        t["se_fmt"] = t["se"].apply(lambda x: f"({x:.2f})")

    # Merge into a single wide table: row_label + (1) and (2)
    out = pd.merge(
        t_cp[["row_label", "coef_fmt", "se_fmt"]].rename(columns={"coef_fmt": "col1_coef", "se_fmt": "col1_se"}),
        t_ls[["row_label", "coef_fmt", "se_fmt"]].rename(columns={"coef_fmt": "col2_coef", "se_fmt": "col2_se"}),
        on="row_label",
        how="outer"
    )

    # Sort rows in substantive tenure order (baseline first, then bins ascending)
    def _tenure_sort_key(label: str) -> int:
        if label == "Elite credential (baseline)":
            return 0
        if "Tenure" in label:
            # label example: "$\\times$ Tenure 3-5 years" or "$\\times$ Tenure 20+ years"
            try:
                x = label.split("Tenure ", 1)[1].split(" years", 1)[0].strip()
            except Exception:
                return 99
            order = {
                "3-5": 1,
                "6-10": 2,
                "11-15": 3,
                "16-20": 4,
                "20+": 5,
            }
            return order.get(x, 99)
        return 99

    out["_sort_key"] = out["row_label"].astype(str).apply(_tenure_sort_key)
    out = out.sort_values(["_sort_key", "row_label"]).drop(columns=["_sort_key"]).reset_index(drop=True)

    write_csv_and_tex(out, stem="t4_tenure_elite", out_dir = OUT_DIR_MAIN, caption=None, label=None)


# Appendix C.6 Early-career behavior (OLS)
########################################################################
def early_career_behavior(df: pd.DataFrame):
    """
    Produces: Early-career judicial behavior and elite credentials
    """
    d = df[df["tenure_raw"].notna() & (df["tenure_raw"] <= 5)].copy()

    outcomes = [
        ("log_total_publications_cum", "Publications"),
        ("avg_log_length_y", "Opinion length (log)"),
        ("reversal_rate_cum_eb", "Reversal rate"),
        ("avg_centrality_cum", "Citation centrality"),
    ]

    controls = """
        C(era10) + C(circuit)
        + age_c + age_sq
        + C(gender)
        + C(ethnicity_coarse, Treatment(reference="White"))
        + LS_p + C_p
    """

    rows = []
    for yvar, ylab in outcomes:
        dd          = d.dropna(subset=[yvar, "LS_p", "C_p", "judge_id"]).copy()
        formula     = f"{yvar} ~ {controls}"
        res         = fit_ols_cluster(dd, formula, cluster_col="judge_id")
        tidy        = extract_tidy(res)

        # Keep only LS_p and C_p
        tidy                = tidy[tidy["term"].isin(["LS_p", "C_p"])].copy()
        tidy["outcome"]     = ylab

        # Format table
        tidy["coef_fmt"]    = tidy.apply(lambda r: f'{r["coef"]:.3f}{r["stars"]}', axis=1)
        tidy["se_fmt"]      = tidy["se"].apply(lambda x: f"({x:.3f})")

        rows.append(tidy[["outcome", "term", "coef_fmt", "se_fmt", "p"]])

    out = pd.concat(rows, ignore_index=True)

    term_map        = {"LS_p": "Elite Law School (LS$_p$)", "C_p": "Elite Clerkship (C$_p$)"}
    out["term"]     = out["term"].map(term_map).fillna(out["term"])

    write_csv_and_tex(
        out,
        stem="A_c6_early_career_behavior",
        out_dir=OUT_DIR / "appendix",
        caption=None,
        label=None,
    )


# Appendix C.6 Within-elite subsample hazard
#########################################################################
def within_elite(df: pd.DataFrame):
    """
    Produces: Promotion effects within elite subsample.
    Here we define elite subsample as judges with LS_p==1 or a top ABA rating.
    """
    # Build elite mask
    elite_mask = pd.Series(False, index=df.index)

    # 1) Elite law school
    elite_mask |= (df["LS_p"] == 1)

    # 2) Top ABA category (highest observed value)
    aba_num = pd.to_numeric(df["aba_rating_ord"], errors="coerce")
    if aba_num.notna().any():
        elite_mask |= (aba_num == aba_num.max())

    # Final elite subsample
    elite_df = df[elite_mask].copy()

    n_judges     = elite_df["judge_id"].nunique()
    n_judgeyears = len(elite_df)
    n_promotions = int(elite_df["event"].sum())
    print(f"Elite subsample (LS_p==1 or top ABA rating): {n_judges:,} judges, "
          f"{n_judgeyears:,} judge-years, {n_promotions:,} promotions")

    formula = """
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

    res                 = fit_hazard_glm(elite_df, formula)
    tidy                = extract_tidy(res)

    # Formating
    keep                = tidy[tidy["term"].isin(["LS_p", "C_p"])].copy()
    keep["coef_fmt"]    = keep.apply(lambda r: f'{r["coef"]:.3f}{r["stars"]}', axis=1)
    keep["se_fmt"]      = keep["se"].apply(lambda x: f"({x:.3f})")

    term_map            = {"LS_p": "Elite Law School (LS$_p$)", "C_p": "Elite Clerkship (C$_p$)"}
    keep["term"]        = keep["term"].map(term_map).fillna(keep["term"])

    out                 = keep[["term", "coef_fmt", "se_fmt", "p"]].rename(columns={"term": "Variable"})
    out.loc[len(out)]   = ["Judges",      f"{n_judges:,}",     "", ""]
    out.loc[len(out)]   = ["Judge-years", f"{n_judgeyears:,}", "", ""]
    out.loc[len(out)]   = ["Promotions",  f"{n_promotions:,}", "", ""]

    write_csv_and_tex(out, stem="A_c7_within_elite", out_dir = OUT_DIR / "appendix", caption=None, label=None)


# A.3b Within-elite subsample hazard -- credential-based definition
# (elite subsample = LS_p==1 OR C_p==1, i.e. at least one elite credential,
# rather than the ABA-rating-based definition used in within_elite() above.
# Kept as a separate function/output so the original A.3 table is untouched.)
#########################################################################
def within_elite_credentials(df: pd.DataFrame):
    """
    Produces: Promotion effects within elite subsample.
    Here we define elite subsample as judges with LS_p==1 or C_p==1
    (i.e. at least one elite credential -- elite law school or elite clerkship).
    """
    elite_mask = (df["LS_p"] == 1) | (df["C_p"] == 1)
    elite_df   = df[elite_mask].copy()

    n_judges     = elite_df["judge_id"].nunique()
    n_judgeyears = len(elite_df)
    n_promotions = int(elite_df["event"].sum())
    print(f"Elite subsample (LS_p==1 or C_p==1): {n_judges:,} judges, "
          f"{n_judgeyears:,} judge-years, {n_promotions:,} promotions")

    formula = """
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

    res                 = fit_hazard_glm(elite_df, formula)
    tidy                = extract_tidy(res)

    # Formating
    keep                = tidy[tidy["term"].isin(["LS_p", "C_p"])].copy()
    keep["coef_fmt"]    = keep.apply(lambda r: f'{r["coef"]:.3f}{r["stars"]}', axis=1)
    keep["se_fmt"]      = keep["se"].apply(lambda x: f"({x:.3f})")

    term_map            = {"LS_p": "Elite Law School (LS$_p$)", "C_p": "Elite Clerkship (C$_p$)"}
    keep["term"]        = keep["term"].map(term_map).fillna(keep["term"])

    out                 = keep[["term", "coef_fmt", "se_fmt", "p"]].rename(columns={"term": "Variable"})
    out.loc[len(out)]   = ["Judges",      f"{n_judges:,}",     "", ""]
    out.loc[len(out)]   = ["Judge-years", f"{n_judgeyears:,}", "", ""]
    out.loc[len(out)]   = ["Promotions",  f"{n_promotions:,}", "", ""]

    write_csv_and_tex(out, stem="A_c7_subsample_elite", out_dir = OUT_DIR / "appendix", caption=None, label=None)


# A.5 Elite credentials with / without citation centrality
##########################################################################
def centrality_mediation(df: pd.DataFrame):
    """
    Produces: Elite credential coefficients with and without citation centrality.
    Shows that conditioning on citation centrality leaves LS_p/C_p essentially
    unchanged, ruling out early legal influence as the primary channel through
    which elite credentials translate into promotion advantages.
    """
    controls = """
        C(era10) + C(circuit)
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
        + government_support_rate_cum_eb
        + company_favorism_rate_cum_eb
    """

    res_a   = fit_hazard_glm(df, f"event ~ {controls}")
    res_b   = fit_hazard_glm(df, f"event ~ {controls} + avg_centrality_cum")

    tidy_a  = extract_tidy(res_a)
    tidy_b  = extract_tidy(res_b)

    keep_terms  = ["LS_p", "C_p", "avg_centrality_cum"]
    tidy_a      = tidy_a[tidy_a["term"].isin(keep_terms)].set_index("term")
    tidy_b      = tidy_b[tidy_b["term"].isin(keep_terms)].set_index("term")

    pct_change  = ((tidy_b["coef"] - tidy_a["coef"]) / tidy_a["coef"].abs() * 100).round(1)

    term_map = {
        "LS_p":                "Elite Law School (LS$_p$)",
        "C_p":                 "Elite Clerkship (C$_p$)",
        "avg_centrality_cum":  "Citation centrality",
    }

    rows = []
    for term, label in term_map.items():
        row = {"term": label}
        if term in tidy_a.index:
            row["model_a_coef"] = f'{tidy_a.loc[term, "coef"]:.3f}{tidy_a.loc[term, "stars"]}'
            row["model_a_se"]   = f'({tidy_a.loc[term, "se"]:.3f})'
        else:
            row["model_a_coef"], row["model_a_se"] = "--", ""

        row["model_b_coef"] = f'{tidy_b.loc[term, "coef"]:.3f}{tidy_b.loc[term, "stars"]}'
        row["model_b_se"]   = f'({tidy_b.loc[term, "se"]:.3f})'
        row["pct_change"]   = f'{pct_change[term]:+.1f}\\%' if term in tidy_a.index else "--"
        rows.append(row)

    rows.append({"term": "Controls",     "model_a_coef": "Yes", "model_a_se": "", "model_b_coef": "Yes", "model_b_se": "", "pct_change": ""})
    rows.append({"term": "Observations", "model_a_coef": f"{int(res_a.nobs):,}", "model_a_se": "", "model_b_coef": f"{int(res_b.nobs):,}", "model_b_se": "", "pct_change": ""})

    out = pd.DataFrame(rows)

    write_csv_and_tex(out, stem="A_c8_centrality_effect", out_dir = OUT_DIR / "appendix", caption=None, label=None)

# Main
###############################################################################
def main():
    """Fit Table 4 and all elite-mechanism appendix tables, writing each to disk."""
    panel   = pd.read_parquet(PANEL_PATH)
    df      = prepare_model_frame(panel, standardize=True, iv=False)

    early_career_behavior(df)
    within_elite(df)
    within_elite_credentials(df)
    tenure_interactions(df)
    centrality_mediation(df)


if __name__ == "__main__":
    main()
    
