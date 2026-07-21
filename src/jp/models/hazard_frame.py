"""
hazard_frame.py

Central feature-prep step shared by every script that fits a model or
builds a table from the hazard panel: coarsens ethnicity, builds era/tenure
bins and quadratics, and (optionally) standardizes the continuous
covariates. Input is the raw panel_hazard.parquet frame; output is a
model-ready DataFrame with the same row count plus derived columns.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from jp.pipeline.time_invariant_features import collapse_ethnicity

def prepare_model_frame(panel: pd.DataFrame, standardize, iv) -> pd.DataFrame:
    """
    Standardize = True will scale the continious variables. The option is here to set to false for the descriptives table
    IV = True will include the IV variables in the model frame. The option is here to set to false for the descriptives and main table
    """

    df = panel.copy()

    # Collapse ethnicity for stability
    ################################################
    df["ethnicity_coarse"]  = df["ethnicity"].apply(collapse_ethnicity)
    df                      = df[df["ethnicity_coarse"].isin(["White", "Black", "Hispanic", "Asian"])].copy()

    # Baseline hazard bins
    ################################################
    df["era10"] = (df["year"] // 10) * 10
    df.loc[df["year"] > 2020, "era10"] = 2020 # otherwise 2025 is only one year

    # ABA coding cleanup
    ################################################
    df["aba_rating_ord"]                                    = pd.to_numeric(df["aba_rating"], errors="coerce")

    df.loc[df["aba_rating_ord"] == 1.5, "aba_rating_ord"]   = 1
    df.loc[df["aba_rating_ord"] == 3.0, "aba_rating_ord"]   = 2

    # Logs
    ################################################
    if "cum_company_cases" in df.columns:
        df["log_cum_company_cases"] = np.log1p(df["cum_company_cases"])
    if "cum_government_cases" in df.columns:
        df["log_cum_government_cases"] = np.log1p(df["cum_government_cases"])

    # Preserve raw (unscaled) values for plotting / interpretability
    df["age_raw"] = df["age"]
    df["tenure_raw"] = df["tenure"]

    # Publication rate robustness variable
    ################################################
    if "total_publications_cum" in df.columns:
        df["tenure_exposure"] = df["tenure_raw"].astype(float) + 1.0
        df["pub_rate_avg"] = df["total_publications_cum"] / df["tenure_exposure"]
        df["log_pub_rate_avg"] = np.log1p(df["pub_rate_avg"])

    # Tenure bins
    bins   = [-np.inf, 2, 5, 10, 15, 20, np.inf]
    labels = ["0-2", "3-5", "6-10", "11-15", "16-20", "20+"]

    df["tenure_bin"] = pd.cut(df["tenure"], bins=bins, labels=labels, right=True)

    # Optional: set an explicit reference category (e.g., "0-2")
    df["tenure_bin"] = df["tenure_bin"].astype("category")
    df["tenure_bin"] = df["tenure_bin"].cat.reorder_categories(labels, ordered=True)

    # Quadratics (center to make the linear effect interpretable at a meaningful reference point)
    ################################################
    df["age_c"] = df["age"] - df["age"].mean()
    df["age_sq"] = df["age_c"] ** 2

    # Scale continuous covariates (keep factors unscaled)
    ################################################
    if standardize==True:
        scale_cols = [
            "reversal_rate_cum_eb",
            "log_total_publications_cum",
            "log_pub_rate_avg",
            "government_support_rate_cum_eb",
            "citation_impact_cum",
            "company_favorism_rate_cum_eb",
            "avg_log_length_y", 
            "avg_centrality_cum",
            "max_centrality_cum",
            "total_centrality_cum",
        ]

        if iv:
            scale_cols+=["iv_min", "iv_mean", "iv_max"]
        scale_cols = [c for c in scale_cols if c in df.columns]
        
        # Median impute before scaling
        for col in scale_cols:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].median())

        scaler = StandardScaler()
        df[scale_cols] = scaler.fit_transform(df[scale_cols])

    # Winsorize centrality to reduce outlier influence
    if 'avg_centrality_cum' in df.columns:
        p99 = df['avg_centrality_cum'].quantile(0.99)
        p01 = df['avg_centrality_cum'].quantile(0.01)
        df['avg_centrality_cum'] = df['avg_centrality_cum'].clip(lower=p01, upper=p99)

    # Impute ABA after conversion (not scaled since ordinal)
    df["aba_rating_ord"] = df["aba_rating_ord"].fillna(df["aba_rating_ord"].median())

    df['avg_centrality_cum (x1e7)'] = df['avg_centrality_cum'] * 1e7
    # df.to_csv("data/artifacts/hazard/panel_model_frame.csv", index=False)
    return df