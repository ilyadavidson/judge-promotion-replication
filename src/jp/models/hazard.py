"""
hazard.py

Fits the discrete-time hazard model (GLM, binomial family, judge-clustered
SEs) used for the main promotion regressions.
"""

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from pathlib import Path
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def apply_cluster_covariance_inplace(res, groups: np.ndarray):
    """
    Attach cluster-robust covariance to a statsmodels GLMResults object,
    using pseudo-inverse bread to handle near-singularity.
    """
    groups = np.asarray(groups)
    if groups.ndim != 1:
        raise ValueError("groups must be a 1-D array")

    score = res.model.score_obs(res.params)
    if score.shape[0] != groups.shape[0]:
        raise ValueError("groups length must match number of observations")

    g = groups.astype(np.int64)
    G = int(g.max()) + 1 if g.size else 0
    k = score.shape[1]

    Sg = np.zeros((G, k), dtype=float)
    np.add.at(Sg, g, score)

    meat = Sg.T @ Sg
    H = res.model.hessian(res.params)
    bread = np.linalg.pinv(-H)

    cov = bread @ meat @ bread
    res.cov_params_default = cov
    res.cov_type = "cluster"
    res.cov_kwds = {"groups": groups, "description": "clustered by judge_id (factorized)"}
    return res

def fit_hazard_glm(df: pd.DataFrame, formula: str):
    """Fit a binomial GLM (logit link) from a patsy formula, with standard
    errors clustered by judge_id."""

    # 1. Construct the outcome vector (y) and design matrix (x) from the patsy formula (with C etc)
    y, X = patsy.dmatrices(formula, df, return_type="dataframe") # adds intercept and expands categorical variables

    # 2. Restrict the original dataframe to the rows actually used in estimation. Patsy might drop rows with missing values.
    df_model = df.loc[X.index].copy()

    # 3. Create a numeric group identifier for each judge. Factorize() maps each unique judge to an integer label.
    # These are used for clustering standard errors at the judge level.
    groups = pd.factorize(df_model["judge_id"].astype(str))[0].astype(np.int64)

    # 4. Initialize a generalized linear model with a Binomial family, with a logit link (default) which estimates the hazard model.
    glm = sm.GLM(y, X, family=sm.families.Binomial())

    # 5. Fit the model using cluster-robust standard errors. Clustering at the judge level accounts for serial correlation
    # across multiple judge-year observations within the same judicial career.

    res = glm.fit(cov_type="cluster", cov_kwds={"groups": groups})

    # 6. Attach the Patsy design info to the result object which preserves variable names, factor coding and reference categories.
    res._patsy_design_info = X.design_info

    return res

def run_and_save_models(df, model_specs, out_dir, save_output=True):
    """Fit fit_hazard_glm for each {name: formula} in model_specs, optionally
    writing each result's summary to <out_dir>/<name>.csv, and return the
    {name: results} dict."""
    out_dir = Path(out_dir)
    if save_output:
        out_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    for name, formula in model_specs.items():
        res = fit_hazard_glm(df, formula)
        results[name] = res

        if save_output:
            out_file = out_dir / f"{name}.csv"
            out_file.write_text(res.summary().as_csv())

    return results
