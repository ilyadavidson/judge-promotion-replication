"""
model_output.py

Tidies statsmodels results into DataFrames and writes them out as paired
CSV/LaTeX files. Used by the appendix tables in 04_elite_mechanisms.py.

Note: star() here uses 4 tiers (adds a dagger for p<0.10), unlike the
3-tier stars()/star() in jp.utils.formatting -- kept separate deliberately
so collapsing them wouldn't silently change published table markers.
"""

import numpy as np
import pandas as pd

def star(p: float) -> str:
    """Significance stars, 4-tier: ***/**/*/dagger for p<.001/.01/.05/.10."""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.10:
        return "†"
    return ""


def extract_tidy(res) -> pd.DataFrame:
    """Tidy a statsmodels result (GLM or OLS) into a term/coef/se/p/stars DataFrame."""
    try:
        tab = res.summary2().tables[1].copy()
        p_col = "P>|z|" if "P>|z|" in tab.columns else "P>|t|"
        out = pd.DataFrame({
            "term": tab.index.astype(str),
            "coef": tab["Coef."].astype(float),
            "se": tab["Std.Err."].astype(float),
            "p": tab[p_col].astype(float),
        })
    except Exception:
        out = pd.DataFrame({
            "term": res.params.index.astype(str),
            "coef": res.params.astype(float).values,
            "se": res.bse.astype(float).values,
            "p": res.pvalues.astype(float).values,
        })

    out["stars"] = out["p"].apply(star)
    return out


def write_csv_and_tex(df: pd.DataFrame, stem: str, out_dir, caption=None, label=None):
    """Write df to <out_dir>/<stem>.csv and a matching booktabs-ready .tex table."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{stem}.csv"
    tex_path = out_dir / f"{stem}.tex"

    df.to_csv(csv_path, index=False)

    latex = df.to_latex(
        index=False,
        escape=False,
        float_format=lambda x: f"{x:.3f}" if isinstance(x, (float, np.floating)) else str(x),
        caption=caption,
        label=label,
    )
    tex_path.write_text(latex)