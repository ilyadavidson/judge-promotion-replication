"""
citation_embeddings.py

Builds early-career judge x opinion citation matrices and NMF embeddings
from them. Split out of time_invariant_features.py, which it used to be
bundled with despite being a separate concern.

Not currently called by any script in scripts/ -- kept for reference /
future use. If reviving this, wire compute_citation_counts ->
build_judge_opinion_matrix_early_career -> nmf_judge_embeddings into the
feature-building pipeline explicitly.
"""

from collections import defaultdict, Counter
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.decomposition import NMF
from sklearn.preprocessing import StandardScaler

from jp.utils.text import norm_id, _split_citation_string, _is_case_citation


def compute_citation_counts(parquet_files, M: int):
    """
    Global top-M cited case strings (across all CAP rows), deduped within opinion.
    Same logic as you used before.
    """
    files = [Path(p) for p in parquet_files]
    citation_counter = Counter()

    for f in files:
        df = pd.read_parquet(f, columns=["cites_to"], dtype_backend="pyarrow")
        cites_to = df["cites_to"].dropna()

        for cites in cites_to:
            if isinstance(cites, str):
                items = _split_citation_string(cites)
            else:
                # if you sometimes have list-like already, keep it; otherwise ignore
                items = cites if isinstance(cites, list) else []

            items = [c for c in items if isinstance(c, str) and _is_case_citation(c)]
            unique_items = set(items)  # within-opinion dedupe
            citation_counter.update(unique_items)

    citation_df = (
        pd.DataFrame.from_dict(citation_counter, orient="index", columns=["citation_count"])
          .sort_values("citation_count", ascending=False)
          .reset_index()
          .rename(columns={"index": "cite"})
    )
    return citation_df.head(M)


def build_early_career_cutoff_lookup(
    j_df: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    frac: float = 0.10,
    commission_date_col: str = "commission date",
    commission_year_col: str = "commission_year",
    judge_id_col: str = "judge id",
    promotion_date_col: str = "promotion_date",   # adjust if your column name differs
    panel_judge_col: str = "judge_id",
    panel_year_col: str = "year",
) -> dict:
    """
    Returns dict: {judge_id_norm: early_cutoff_timestamp}

    Early cutoff = commission_date + frac * (career_end - commission_date)
    commission_date is taken from `commission date` when available, otherwise from `commission_year`.

    career_end:
      - promotion_date if available
      - else Dec 31 of the judge's last panel year
    """

    if not (0 < frac <= 1):
        raise ValueError("frac must be in (0, 1].")

    j = j_df.copy()

    # normalize judge ids
    j["judge_id_norm"] = j[judge_id_col].astype(str).map(norm_id)

    # commission_date: prefer exact commission date if available; else fall back to Jan 1 of commission year
    if commission_date_col in j.columns:
        j["commission_date"] = pd.to_datetime(j[commission_date_col], errors="coerce")
    else:
        j["commission_date"] = pd.NaT

    if j["commission_date"].isna().all():
        # fall back to commission year if date is missing
        if commission_year_col not in j.columns:
            raise KeyError(
                f"Neither '{commission_date_col}' nor '{commission_year_col}' is present in j_df. "
                "Provide one of them or rename the columns passed into build_early_career_cutoff_lookup()."
            )
        j[commission_year_col] = pd.to_numeric(j[commission_year_col], errors="coerce")
        j["commission_date"] = pd.to_datetime(
            j[commission_year_col].astype("Int64").astype(str) + "-01-01",
            errors="coerce",
        )

    # promotion_date (optional)
    if promotion_date_col in j.columns:
        j["promotion_date"] = pd.to_datetime(j[promotion_date_col], errors="coerce")
    else:
        j["promotion_date"] = pd.NaT

    # last year in panel per judge => career_end fallback
    p = panel[[panel_judge_col, panel_year_col]].copy()
    p["judge_id_norm"] = p[panel_judge_col].astype(str).map(norm_id)
    p[panel_year_col] = pd.to_numeric(p[panel_year_col], errors="coerce").astype("Int64")
    last_panel_year = p.dropna(subset=[panel_year_col]).groupby("judge_id_norm")[panel_year_col].max()

    # career_end_date
    def _career_end(row):
        jid = row["judge_id_norm"]
        if pd.notna(row["promotion_date"]):
            return row["promotion_date"]
        y = last_panel_year.get(jid, pd.NA)
        if pd.isna(y):
            return pd.NaT
        return pd.Timestamp(int(y), 12, 31)

    j["career_end_date"] = j.apply(_career_end, axis=1)

    # compute early cutoff
    # guard against missing/invalid dates
    j = j.dropna(subset=["judge_id_norm", "commission_date", "career_end_date"])

    # if career_end <= commission_date, force cutoff = career_end
    tenure_days = (j["career_end_date"] - j["commission_date"]).dt.days.clip(lower=0)
    early_days = (tenure_days * frac).round().astype(int)

    j["early_cutoff_date"] = j["commission_date"] + pd.to_timedelta(early_days, unit="D")

    # return lookup
    return pd.Series(j["early_cutoff_date"].values, index=j["judge_id_norm"]).to_dict()


def build_judge_opinion_matrix_early_career(
    parquet_files,
    top_opinions: pd.DataFrame,
    j_df: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    frac: float = 0.10,
    judge_col: str = "opinion_author_id",
    cites_to_col: str = "cites_to",
    decision_date_col: str = "decision_date",
):
    """
    Builds a judge x opinion matrix using ONLY citations made in the first `frac`
    of each judge's tenure (tenure end = promotion date if present, else last panel year).
    """

    files = [Path(p) for p in parquet_files]

    top_list = list(top_opinions["cite"])
    top_set  = set(top_list)

    # early-career cutoff per judge
    early_cutoff_lookup = build_early_career_cutoff_lookup(
        j_df=j_df,
        panel=panel,
        frac=frac,
        judge_id_col="judge id",
        commission_date_col="commission date",
        promotion_date_col="promotion_date",  # rename if needed
        panel_judge_col="judge_id",
        panel_year_col="year",
    )

    A_counts = defaultdict(Counter)

    for f in files:
        df = pd.read_parquet(
            f,
            columns=[judge_col, cites_to_col, decision_date_col],
            dtype_backend="pyarrow",
        )

        df = df.dropna(subset=[judge_col, decision_date_col, cites_to_col])
        df[decision_date_col] = pd.to_datetime(df[decision_date_col], errors="coerce")
        df = df[df[decision_date_col].notna()]

        df["_jid_norm"] = df[judge_col].astype(str).map(norm_id)
        df["early_cutoff"] = df["_jid_norm"].map(early_cutoff_lookup)
        df = df.dropna(subset=["early_cutoff"])

        # keep only citations made in early-career window
        df_use = df[df[decision_date_col] <= df["early_cutoff"]]

        for _, row in df_use.iterrows():
            j_norm = row["_jid_norm"]
            cites  = row[cites_to_col]

            if not isinstance(cites, str):
                continue

            items = _split_citation_string(cites)
            items = [c for c in items if isinstance(c, str) and _is_case_citation(c)]

            # dedupe within opinion
            unique_items = set(items)

            # only count top-M
            for cited in unique_items:
                if cited in top_set:
                    A_counts[j_norm][cited] += 1

    # Build J x M matrix over judges in your panel (hazard universe)
    panel_judges = sorted(panel["judge_id"].astype(str).map(norm_id).dropna().unique())
    A = pd.DataFrame(0, index=panel_judges, columns=top_list, dtype=int)

    for j_norm, counter in A_counts.items():
        if j_norm not in A.index:
            continue
        for op, cnt in counter.items():
            A.at[j_norm, op] = cnt

    # normalize rows
    A_norm = A.div(A.sum(axis=1), axis=0).fillna(0.0)
    return A_norm


def nmf_judge_embeddings(A: pd.DataFrame, n_components: int):
    """Reduce the judge x opinion citation matrix to n_components dimensions via
    NMF, then standardize the resulting embeddings."""
    V               = A.values
    nmf             = NMF(n_components=n_components, max_iter=1000)
    cols            = [f'NMF_dim{i}' for i in range(n_components)]
    W_cite          = pd.DataFrame(nmf.fit_transform(V), index=A.index, columns=cols) # shape: (J, m)
    SS              = StandardScaler()
    W_cite          = pd.DataFrame(SS.fit_transform(W_cite), index=W_cite.index, columns=W_cite.columns)
    return W_cite, nmf
