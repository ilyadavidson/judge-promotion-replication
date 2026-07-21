"""
regression.py

OLS-with-clustered-SEs helper, used by the OLS appendix specifications
(e.g. early-career behavior in 04_elite_mechanisms.py) that don't need the
GLM machinery in jp.models.hazard.
"""

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm

def fit_ols_cluster(df: pd.DataFrame, formula: str, cluster_col: str = "judge_id"):
    """Fit OLS from a patsy formula with standard errors clustered by cluster_col."""
    y, X = patsy.dmatrices(formula, df, return_type="dataframe")
    df_model = df.loc[X.index].copy()
    groups = pd.factorize(df_model[cluster_col].astype(str))[0].astype(np.int64)
    res = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    return res