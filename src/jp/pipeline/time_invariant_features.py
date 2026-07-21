"""
time_invariant_features.py

Builds the time-invariant judge-level fields (ethnicity bucketing, the
person-year risk panel) used to construct the hazard panel. Actively used
by the feature-building pipeline that produces data/panel_hazard.parquet.

For the (currently unused by any active script) early-career citation
embedding functions, see jp.pipeline.citation_embeddings.
"""

import pandas as pd
import numpy as np


def collapse_ethnicity(x):
    """Collapse fine-grained ethnicity strings into coarse, estimable categories."""
    if pd.isna(x):
        return "Unknown"
    s = str(x).strip().lower()
    # Common buckets
    if "hisp" in s or "latino" in s:
        return "Hispanic"
    if "black" in s or "african" in s:
        return "Black"
    if "asian" in s or "pacific" in s:
        return "Asian"
    if "white" in s:
        return "White"
    return "Unknown"


def _to_year(series):
    """Parse a date-like series and return the year as an integer series."""
    dt = pd.to_datetime(series, errors="coerce")
    return dt.dt.year


def build_panel_time_invariant(
    judges: pd.DataFrame,
    *,
    end_year: int = 2025,
    id_col: str = "judge_id",
    commission_col: str = "commission date",
    termination_col: str = "termination date",
    promotion_col: str = "promotion_date",
    birth_year_col: str = "birth year",
    death_year_col: str = "death year",
    # include whatever invariant columns you want here:
    invariant_cols = (
        "is_promoted",
        "ethnicity",
        "gender",
        "party_of_appointing_president",
        "aba_rating",
        "LS_p",
        "C_p",
        "circuit",                # baseline circuit for now
        "birth_year",
        "commission_year",
        # plus any early-career embedding columns, e.g. "emb_pc1"... "emb_pc10"
    ),
):
    """Expand one row per judge into one row per judge-year (the risk panel),
    with the event indicator set to 1 in the promotion year and right-censoring
    at retirement, death, or end_year."""
    j = judges.copy()
    j = j.rename(columns={"judge id": "judge_id", "party of appointing president": "party_of_appointing_president", 'aba rating': 'aba_rating'})
    # Years from dates
    j["commission_year"]  = _to_year(j[commission_col])
    j["termination_year"] = _to_year(j[termination_col])
    j["promotion_year"]   = _to_year(j[promotion_col])

    # Ensure we only treat promotion_year as an event time for judges marked as promoted.
    # Some rows may have a promotion_date populated even when is_promoted == 0 (data issues / merges).
    if "is_promoted" in j.columns:
        j["is_promoted"] = pd.to_numeric(j["is_promoted"], errors="coerce")
        j.loc[j["is_promoted"] != 1, "promotion_year"] = np.nan

    # Birth/death are already years in your data, but coerce to numeric
    j["birth_year"] = pd.to_numeric(j[birth_year_col], errors="coerce")
    j["death_year"] = pd.to_numeric(j[death_year_col], errors="coerce")

    # Drop judges without commission year (can’t enter risk set)
    j = j[j["commission_year"].notna()].copy()
    j["commission_year"] = j["commission_year"].astype(int)

    # Define end year per judge (censoring): min(end_year, termination_year, death_year)
    # Define end year per judge (censoring)
    # If promoted, the risk period ends at promotion (promotion is the event, not censoring).
    # If not promoted, censor at min(study end, termination, death).
    cand_censor = pd.DataFrame({
        "end_of_window": end_year,           # scalar broadcast
        "term": j["termination_year"],
        "death": j["death_year"],
    })

    j["raw_censor_year"] = cand_censor.min(axis=1, skipna=True)

    j["end_year"] = np.where(
        j["promotion_year"].notna(),
        j["promotion_year"],
        j["raw_censor_year"],
    )

    j["end_year"] = j["end_year"].astype(int)

    # Expand to person-year
    rows = []
    keep_cols = [c for c in invariant_cols if c in j.columns]

    for r in j.itertuples(index=False):
        start = int(getattr(r, "commission_year"))
        end   = int(getattr(r, "end_year"))
        if end < start:
            continue

        promo_year = getattr(r, "promotion_year")
        is_promoted = getattr(r, "is_promoted", None)
        promo_year = int(promo_year) if (pd.notna(promo_year) and is_promoted == 1) else None

        base = {id_col: getattr(r, id_col)}
        for c in keep_cols:
            base[c] = getattr(r, c)

        for year in range(start, end + 1):
            event = 1 if (promo_year is not None and year == promo_year) else 0

            rows.append({
                **base,
                "year": year,
                "event": event,
            })

    panel = pd.DataFrame(rows)

    # Keep only years up to (and including) first promotion year
    first_promo = panel.loc[panel["event"] == 1].groupby(id_col)["year"].min()
    panel = panel.merge(first_promo.rename("first_promo_year"), on=id_col, how="left")
    panel = panel[(panel["first_promo_year"].isna()) | (panel["year"] <= panel["first_promo_year"])].copy()
    panel.drop(columns=["first_promo_year"], inplace=True)

    return panel
