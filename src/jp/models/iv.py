"""
iv.py

Shared IV-analysis toolkit for the panel-harshness reversal-rate instrument:
instrument construction, IV sample assembly, first/second-stage + balance
regressions, and LaTeX table builders.

Assumes appellate_cases has already been built (judges_ids parsed into
real lists, 'reversed' outcome already derived) and saved to
APPELLATE_CASES_PARQUET -- this module does not reconstruct it from raw
CAP/CourtListener/opinion-text data.

Used by scripts/appendix/05_iv_analysis.py (full appendix: sample coverage,
IV estimates, balance tests).
"""

import ast
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from pathlib import Path

from jp.utils.formatting import stars, join_coef_row, join_se_row, join_scalar_row, table_header
from jp.models.hazard_frame import prepare_model_frame

# PATHS 
PANEL_PATH              = Path("data/panel_hazard.parquet")
APPELLATE_CASES_PARQUET = Path("data/iv/appellate_cases.parquet")

# CANONICAL VARIABLE NAMES
VAR_OUTCOME          = "event"
VAR_TREATMENT        = "reversal_rate_cum_eb"
VAR_INSTRUMENT       = "iv_min"
VAR_INSTRUMENT_MEAN  = "iv_mean"
VAR_INSTRUMENT_MAX   = "iv_max"
VAR_JUDGE_ID         = "judge_id"
VAR_CIRCUIT          = "circuit"

MIN_CASES_PER_APPELLATE_JUDGE  = 5
MIN_APPEALS_PER_DISTRICT_JUDGE = 3
MIN_PRE_T_APPEALS              = 3

# ------------------------------------------------------------
# STEP 2: BUILD INSTRUMENT
# For each case c involving district judge d, compute the
# leave-out reversal propensity for each appellate judge on
# the panel (excluding d's cases), then take per-case
# min / mean / max.  The judge-level instrument is the mean
# of these case-level values across all of d's appeals.
# This matches the paper's formula:
#   Z^{min}_d = (1/N_j) sum_c p^{min}_{c,-d}
# ------------------------------------------------------------
def build_instrument(appellate_cases: pd.DataFrame):
    """Build the time-invariant leave-out instrument: for each district
    judge, the mean across their appeals of each appeal's panel-min/mean/max
    leave-out reversal propensity. Returns (judge_iv, appellate_judge_stats)."""
    DIST_COL     = "district judge id"
    PANEL_COL    = "judges_ids"
    CASE_ID_COL  = "unique_id.1"
    REVERSED_COL = "reversed"

    usable = appellate_cases.dropna(subset=[DIST_COL, PANEL_COL]).copy()

    def _parse(x):
        """Coerce a parquet-round-tripped panel-judges cell (list, ndarray,
        or stringified list) into a plain Python list."""
        if isinstance(x, list):
            return x
        if isinstance(x, np.ndarray):
            return x.tolist()
        try:
            return ast.literal_eval(x)
        except Exception:
            return []

    usable[PANEL_COL] = usable[PANEL_COL].apply(_parse)
    usable = usable[usable[PANEL_COL].apply(len) > 0].copy()

    appellate_long = (
        usable
        .explode(PANEL_COL)
        .rename(columns={PANEL_COL: "appellate_judge_id"})
        .dropna(subset=["appellate_judge_id"])
        .copy()
    )
    appellate_long["appellate_judge_id"] = appellate_long["appellate_judge_id"].astype(str)
    appellate_long[DIST_COL]             = appellate_long[DIST_COL].astype(str)

    # Global appellate-judge reversal propensity (used only for initial merge)
    appellate_judge_stats = (
        appellate_long
        .groupby("appellate_judge_id")
        .agg(
            n_cases=(CASE_ID_COL, "nunique"),
            judge_reversal_rate=(REVERSED_COL, "mean"),
        )
        .reset_index()
    )
    appellate_judge_stats = appellate_judge_stats[
        appellate_judge_stats["n_cases"] >= MIN_CASES_PER_APPELLATE_JUDGE
    ].copy()

    appellate_long = appellate_long.merge(
        appellate_judge_stats[["appellate_judge_id", "judge_reversal_rate"]],
        on="appellate_judge_id", how="inner"
    )

    # Leave-out instrument construction
    district_judges = appellate_long[DIST_COL].unique().tolist()
    records = []

    for dj in district_judges:
        dj_mask = appellate_long[DIST_COL] == dj
        lo_long = appellate_long[~dj_mask]

        # Recompute appellate-judge rates excluding this district judge's cases
        lo_counts = lo_long.groupby("appellate_judge_id")[CASE_ID_COL].nunique()
        lo_rates  = (
            lo_long
            .groupby("appellate_judge_id")[REVERSED_COL]
            .mean()
            .reset_index()
            .rename(columns={REVERSED_COL: "lo_rate"})
        )
        eligible = lo_counts[lo_counts >= MIN_CASES_PER_APPELLATE_JUDGE].index
        lo_rates = lo_rates[lo_rates["appellate_judge_id"].isin(eligible)]

        dj_long = appellate_long[dj_mask].merge(lo_rates, on="appellate_judge_id", how="inner")

        # Per-case min / mean / max of leave-out panel propensity
        focal_case_iv = (
            dj_long
            .groupby(CASE_ID_COL)["lo_rate"]
            .agg(panel_min="min", panel_mean="mean", panel_max="max")
            .reset_index()
        )

        if len(focal_case_iv) < MIN_APPEALS_PER_DISTRICT_JUDGE:
            continue

        records.append({
            "judge_id":          dj,
            VAR_INSTRUMENT:      focal_case_iv["panel_min"].mean(),
            VAR_INSTRUMENT_MEAN: focal_case_iv["panel_mean"].mean(),
            VAR_INSTRUMENT_MAX:  focal_case_iv["panel_max"].mean(),
            "n_appeals_for_iv":  len(focal_case_iv),
        })

    judge_iv = pd.DataFrame(records)
    print(f"  Appellate judges retained (≥{MIN_CASES_PER_APPELLATE_JUDGE} cases): "
          f"{len(appellate_judge_stats):,}")
    print(f"  District judges with instrument (≥{MIN_APPEALS_PER_DISTRICT_JUDGE} appeals): "
          f"{len(judge_iv):,}")
    return judge_iv, appellate_judge_stats


# ------------------------------------------------------------
# STEP 2b: PRE-t (TIME-VARYING) INSTRUMENT -- ROBUSTNESS
# Addresses the look-ahead property of the time-invariant instrument above
# (build_instrument aggregates across a judge's whole career, so an early
# judge-year's instrument can reflect appeals decided years later). This
# variant restricts each judge-year's instrument to appeals decided
# strictly before that year.
# ------------------------------------------------------------
def per_case_leave_out_rates() -> pd.DataFrame:
    """One row per (district judge, appealed case, decision year): leave-out
    panel propensity, computed by subtracting the judge's own contribution
    from each appellate judge's global reversal record (equivalent to, but
    much cheaper than, excluding-and-recomputing per district judge)."""
    appellate = pd.read_parquet(
        APPELLATE_CASES_PARQUET,
        columns=["district judge id", "judges_ids", "decision_date", "unique_id.1", "reversed"],
    ).dropna(subset=["district judge id", "judges_ids"])

    appellate["judges_ids"] = appellate["judges_ids"].apply(
        lambda x: x.tolist() if isinstance(x, np.ndarray) else (x if isinstance(x, list) else [])
    )
    appellate = appellate[appellate["judges_ids"].apply(len) > 0].copy()
    appellate["decision_year"] = pd.to_datetime(appellate["decision_date"], errors="coerce").dt.year
    appellate = appellate.dropna(subset=["decision_year"])
    appellate["decision_year"] = appellate["decision_year"].astype(int)
    appellate["district judge id"] = appellate["district judge id"].astype(str)

    long = (appellate.explode("judges_ids")
                      .rename(columns={"judges_ids": "appellate_judge_id"})
                      .dropna(subset=["appellate_judge_id"]))
    long["appellate_judge_id"] = long["appellate_judge_id"].astype(str)

    global_stats = long.groupby("appellate_judge_id").agg(
        n_global=("unique_id.1", "nunique"), sum_global=("reversed", "sum"))
    own = long.groupby(["district judge id", "appellate_judge_id"]).agg(
        n_own=("unique_id.1", "nunique"), sum_own=("reversed", "sum")).reset_index()

    lo = own.merge(global_stats, on="appellate_judge_id")
    lo["n_lo"]    = lo["n_global"] - lo["n_own"]
    lo["lo_rate"] = (lo["sum_global"] - lo["sum_own"]) / lo["n_lo"]
    lo = lo[lo["n_lo"] >= MIN_CASES_PER_APPELLATE_JUDGE]

    return (long.merge(lo[["district judge id", "appellate_judge_id", "lo_rate"]],
                        on=["district judge id", "appellate_judge_id"], how="inner")
                 .groupby(["district judge id", "unique_id.1", "decision_year"])["lo_rate"]
                 .mean().reset_index())


def build_pre_t_instrument(case_lo: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """For each judge-year (d, t), average leave-out propensity over d's
    appeals decided strictly before year t (cumulative-through-last-prior-year
    join, via merge_asof -- no per-row loop)."""
    by_year = (case_lo.groupby(["district judge id", "decision_year"])
                       .agg(n=("lo_rate", "size"), total=("lo_rate", "sum"))
                       .reset_index()
                       .rename(columns={"district judge id": "judge_id", "decision_year": "year"})
                       .sort_values(["judge_id", "year"]))
    by_year["cum_n"]     = by_year.groupby("judge_id")["n"].cumsum()
    by_year["cum_total"] = by_year.groupby("judge_id")["total"].cumsum()

    merged = pd.merge_asof(
        panel[["judge_id", "year"]].sort_values("year"),
        by_year[["judge_id", "year", "cum_n", "cum_total"]].sort_values("year"),
        by="judge_id", on="year", direction="backward", allow_exact_matches=False,
    )
    merged["iv_pre_t"] = merged["cum_total"] / merged["cum_n"]
    merged.loc[merged["cum_n"] < MIN_PRE_T_APPEALS, "iv_pre_t"] = np.nan
    return merged[["judge_id", "year", "iv_pre_t"]]


def run_pre_t_variant(panel_raw: pd.DataFrame) -> dict:
    """Builds the pre-t instrument, standardises it, and fits the same
    first-stage / control-function second-stage / balance regressions as
    run_all_variants(), returning a results dict keyed the same way so it
    can be passed straight into make_table_a6 / make_table_a7."""
    panel = panel_raw.copy()
    panel[VAR_JUDGE_ID] = panel[VAR_JUDGE_ID].astype(str)

    case_lo  = per_case_leave_out_rates()
    pre_t_iv = build_pre_t_instrument(case_lo, panel)

    df = prepare_model_frame(panel, standardize=True, iv=False).merge(
        pre_t_iv, on=[VAR_JUDGE_ID, "year"], how="left")
    df = df.dropna(subset=["iv_pre_t"]).copy()
    df["iv_pre_t"] = (df["iv_pre_t"] - df["iv_pre_t"].mean()) / df["iv_pre_t"].std()

    fs = smf.ols(
        f"{VAR_TREATMENT} ~ iv_pre_t + C({VAR_CIRCUIT}) + age_c + age_sq + C(tenure_bin)"
        " + copartisan + LS_p + C_p",
        data=df,
    ).fit(cov_type="cluster", cov_kwds={"groups": df[VAR_JUDGE_ID]})

    df["fs_resid"] = fs.resid
    ss = smf.glm(
        f"{VAR_OUTCOME} ~ {VAR_TREATMENT} + fs_resid + C({VAR_CIRCUIT}) + age_c + age_sq + C(tenure_bin)"
        " + copartisan + LS_p + C_p",
        data=df, family=sm.families.Binomial(),
    ).fit(cov_type="cluster", cov_kwds={"groups": df[VAR_JUDGE_ID]})

    judge_level = df.groupby(VAR_JUDGE_ID).agg(
        iv_pre_t=("iv_pre_t", "first"), LS_p=("LS_p", "first"),
        C_p=("C_p", "first"), copartisan=("copartisan", "mean"),
    ).dropna()
    balance = smf.ols("iv_pre_t ~ LS_p + C_p + copartisan", data=judge_level).fit()

    coef, se = fs.params["iv_pre_t"], fs.bse["iv_pre_t"]
    return {
        "Pre-t IV": {
            "fs_coef": coef, "fs_se": se, "fs_p": fs.pvalues["iv_pre_t"],
            "F": (coef / se) ** 2, "R2_fs": fs.rsquared, "N": int(ss.nobs),
            "n_judges": df[VAR_JUDGE_ID].nunique(),
            "n_promotions": int(df[VAR_OUTCOME].sum()),
            "ss_treat_coef": ss.params[VAR_TREATMENT],
            "ss_treat_se":   ss.bse[VAR_TREATMENT],
            "ss_treat_p":    ss.pvalues[VAR_TREATMENT],
            "ss_resid_coef": ss.params["fs_resid"],
            "ss_resid_se":   ss.bse["fs_resid"],
            "ss_resid_p":    ss.pvalues["fs_resid"],
            "balance": balance, "n_balance": int(balance.nobs),
        }
    }


# ------------------------------------------------------------
# STEP 3: BUILD IV SAMPLE
# Takes the RAW panel (not pre-prepared) -- merges the instrument on
# first, drops zero-promotion circuits, then runs the standard prep and
# standardises treatment + instrument together in one pass via
# prepare_model_frame.
# ------------------------------------------------------------
def build_iv_sample(panel_raw: pd.DataFrame, judge_iv: pd.DataFrame) -> pd.DataFrame:
    """Merge the instrument onto the raw panel, drop judges without an
    instrument and circuits with zero promotions, then standardize."""
    panel_raw               = panel_raw.copy()
    judge_iv                = judge_iv.copy()
    panel_raw[VAR_JUDGE_ID] = panel_raw[VAR_JUDGE_ID].astype(str)
    judge_iv["judge_id"]    = judge_iv["judge_id"].astype(str)

    merged = panel_raw.merge(
        judge_iv[["judge_id", VAR_INSTRUMENT, VAR_INSTRUMENT_MEAN, VAR_INSTRUMENT_MAX]],
        left_on=VAR_JUDGE_ID, right_on="judge_id", how="left"
    )
    merged = merged[merged[VAR_INSTRUMENT].notna()].copy()

    # Drop circuits with no promotion events (GLM requirement) -- must
    # happen before standardisation, since StandardScaler's mean/std
    # depend on which rows are included in the fit.
    good_circuits = merged.groupby(VAR_CIRCUIT)[VAR_OUTCOME].sum()
    good_circuits = good_circuits[good_circuits > 0].index
    merged = merged[merged[VAR_CIRCUIT].isin(good_circuits)].copy()

    return prepare_model_frame(merged, standardize=True, iv=True)


# ------------------------------------------------------------
# STEP 4: RUN ALL INSTRUMENT VARIANTS
# Returns a dict keyed by label with regression results and
# the balance model for each variant.
# ------------------------------------------------------------
def run_all_variants(iv_sample: pd.DataFrame) -> dict:
    """Fit first-stage / control-function second-stage / balance regressions
    for each of the min/mean/max instrument variants, returning a dict keyed
    by variant label."""
    judge_level = (
        iv_sample
        .groupby(VAR_JUDGE_ID)
        .agg({
            VAR_TREATMENT:       "last",
            VAR_INSTRUMENT:      "first",
            VAR_INSTRUMENT_MEAN: "first",
            VAR_INSTRUMENT_MAX:  "first",
            "LS_p":              "first",
            "C_p":               "first",
            "copartisan":        "mean",
            VAR_CIRCUIT:         "first",
        })
        .dropna()
    )

    variants = [
        ("Min IV",  VAR_INSTRUMENT),
        ("Mean IV", VAR_INSTRUMENT_MEAN),
        ("Max IV",  VAR_INSTRUMENT_MAX),
    ]

    results = {}
    for label, instr in variants:
        fs_formula = (
            f"{VAR_TREATMENT} ~ {instr}"
            f" + C({VAR_CIRCUIT}) + age_c + age_sq + C(tenure_bin)"
            f" + copartisan + LS_p + C_p"
        )
        ss_formula = (
            f"{VAR_OUTCOME} ~ {VAR_TREATMENT} + fs_resid"
            f" + C({VAR_CIRCUIT}) + age_c + age_sq + C(tenure_bin)"
            f" + copartisan + LS_p + C_p"
        )
        balance_formula = f"{instr} ~ LS_p + C_p + copartisan"

        fs = smf.ols(fs_formula, data=iv_sample).fit(
            cov_type="cluster",
            cov_kwds={"groups": iv_sample[VAR_JUDGE_ID]}
        )

        iv2 = iv_sample.copy()
        iv2["fs_resid"] = fs.resid

        ss = smf.glm(ss_formula, data=iv2, family=sm.families.Binomial()).fit(
            cov_type="cluster",
            cov_kwds={"groups": iv2[VAR_JUDGE_ID]}
        )

        balance = smf.ols(balance_formula, data=judge_level).fit()

        coef_fs = fs.params[instr]
        se_fs   = fs.bse[instr]
        p_fs    = fs.pvalues[instr]

        results[label] = {
            "fs_coef":       coef_fs,
            "fs_se":         se_fs,
            "fs_p":          p_fs,
            "F":             (coef_fs / se_fs) ** 2,
            "R2_fs":         fs.rsquared,
            "N":             int(ss.nobs),
            "n_judges":      iv2[VAR_JUDGE_ID].nunique(),
            "n_promotions":  int(iv2[VAR_OUTCOME].sum()),
            "ss_treat_coef": ss.params[VAR_TREATMENT],
            "ss_treat_se":   ss.bse[VAR_TREATMENT],
            "ss_treat_p":    ss.pvalues[VAR_TREATMENT],
            "ss_resid_coef": ss.params["fs_resid"],
            "ss_resid_se":   ss.bse["fs_resid"],
            "ss_resid_p":    ss.pvalues["fs_resid"],
            "balance":       balance,
            "n_balance":     int(balance.nobs),
        }

    return results


# ------------------------------------------------------------
# TABLE A5: SAMPLE COVERAGE
# ------------------------------------------------------------
def make_table_a5(panel: pd.DataFrame, iv_sample: pd.DataFrame,
                  judge_iv: pd.DataFrame) -> str:
    """Render sample-size/coverage counts (panel vs. IV subsample) as a LaTeX table."""
    rows = {
        "Original hazard panel (judge-years)":     len(panel),
        "Judge-years with non-missing instrument":  len(iv_sample),
        "Original promotions":                      int(panel[VAR_OUTCOME].sum()),
        "Promotions in the IV sample":              int(iv_sample[VAR_OUTCOME].sum()),
        "Judges with instrument":                   judge_iv["judge_id"].nunique(),
    }
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Sample construction and instrument coverage}",
        r"\label{tab:iv_sample}",
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Quantity & Value \\",
        r"\midrule",
    ]
    for k, v in rows.items():
        lines.append(f"{k} & {v:,} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# ------------------------------------------------------------
# TABLE A6: IV ESTIMATES (min / mean / max side by side)
# ------------------------------------------------------------
def make_table_a6(results: dict) -> str:
    """Render first-stage + control-function second-stage estimates for each
    instrument variant, side by side, as a LaTeX table."""
    cols   = list(results.keys())
    header = table_header(cols)
    ncols  = len(cols)

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{IV Estimates: Panel Harshness Exposure and Promotion}",
        r"\label{tab:iv_estimates}",
        r"\begin{tabular}{l" + "c" * ncols + "}",
        r"\toprule",
        f" & {header} \\\\",
        r"\midrule",
        r"\textit{First stage} \\",
        f"Leave-out panel propensity & {join_coef_row(results, cols, 'fs_coef', 'fs_p')} \\\\",
        f" & {join_se_row(results, cols, 'fs_se')} \\\\",
        f"F-statistic & {join_scalar_row(results, cols, 'F', '{:.2f}')} \\\\",
        r"\midrule",
        r"\textit{Second stage (IV)} \\",
        f"Reversal rate (instrumented) & {join_coef_row(results, cols, 'ss_treat_coef', 'ss_treat_p')} \\\\",
        f" & {join_se_row(results, cols, 'ss_treat_se')} \\\\",
        f"Control function residual & {join_coef_row(results, cols, 'ss_resid_coef', 'ss_resid_p')} \\\\",
        f" & {join_se_row(results, cols, 'ss_resid_se')} \\\\",
        r"\midrule",
        f"Observations (judge-years) & {join_scalar_row(results, cols, 'N', '{:,}')} \\\\",
        f"Judges & {join_scalar_row(results, cols, 'n_judges', '{:,}')} \\\\",
        f"Promotions & {join_scalar_row(results, cols, 'n_promotions', '{:,}')} \\\\",
        f"$R^2$ (first stage) & {join_scalar_row(results, cols, 'R2_fs', '{:.3f}')} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{flushleft}",
        r"\footnotesize",
        r"Notes: Standard errors clustered by judge in parentheses. "
        r"The control-function approach (2SRI) is used for the nonlinear second stage. "
        r"*** $p<0.001$, ** $p<0.01$, * $p<0.05$.",
        r"\end{flushleft}",
        r"\end{table}",
    ]
    return "\n".join(lines)


# ------------------------------------------------------------
# TABLE A7: BALANCE / EXOGENEITY (min / mean / max side by side)
# ------------------------------------------------------------
def make_table_a7(results: dict) -> str:
    """Render each instrument variant's balance regression (on LS_p, C_p,
    copartisan) side by side, as a LaTeX table."""
    cols = list(results.keys())
    bal_vars = {
        "LS_p":       "Elite law school",
        "C_p":        "Elite clerkship",
        "copartisan": "Copartisan president",
    }
    n_obs  = results[cols[0]]["n_balance"]
    header = table_header(cols)
    ncols  = len(cols)

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Balance / Exogeneity Tests for Alternative Instruments}",
        r"\label{tab:iv_balance}",
        r"\begin{tabular}{l" + "c" * ncols + "}",
        r"\toprule",
        f" & {header} \\\\",
        r"\midrule",
    ]
    for var, label in bal_vars.items():
        coefs = " & ".join(
            f"{results[c]['balance'].params[var]:.4f}{stars(results[c]['balance'].pvalues[var])}"
            for c in cols
        )
        ses = " & ".join(f"({results[c]['balance'].bse[var]:.4f})" for c in cols)
        lines.append(f"{label} & {coefs} \\\\")
        lines.append(f" & {ses} \\\\")

    lines += [
        r"\midrule",
        f"Observations & \\multicolumn{{{ncols}}}{{c}}{{{n_obs:,}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{flushleft}",
        r"\footnotesize",
        r"Notes: Each instrument is regressed on pre-determined judge characteristics "
        r"(judge-level sample). Standard errors in parentheses. "
        r"*** $p<0.001$, ** $p<0.01$, * $p<0.05$.",
        r"\end{flushleft}",
        r"\end{table}",
    ]
    return "\n".join(lines)
