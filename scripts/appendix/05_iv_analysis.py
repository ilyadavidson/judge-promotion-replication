"""
05_iv_analysis.py

Builds the panel-harshness leave-out instrument, runs the first-stage /
control-function second-stage / balance regressions (main time-invariant
instrument plus the pre-t robustness variant), and writes the appendix IV
tables.

Input:
- data/panel_hazard.parquet
- data/iv/appellate_cases.parquet

Output:
- output/tables/appendix/tableD11_iv_estimates.tex
- output/tables/appendix/tableD12_iv_balance.tex
- output/tables/appendix/tableD_pre_t_iv_estimates.tex
- output/tables/appendix/tableD_pre_t_iv_balance.tex
"""
from pathlib import Path
import pandas as pd

from jp.models.iv import (
    APPELLATE_CASES_PARQUET,
    build_instrument,
    build_iv_sample,
    run_all_variants,
    run_pre_t_variant,
    make_table_a6,
    make_table_a7,
)

PANEL_PATH = Path("data/panel_hazard.parquet")
OUT_TABLES = Path("output/tables/appendix")
OUT_TABLES.mkdir(parents=True, exist_ok=True)

def main():
    """Build the IV sample, fit both instrument variants, and write the appendix tables."""
    panel_raw       = pd.read_parquet(PANEL_PATH)
    appellate_cases = pd.read_parquet(
        APPELLATE_CASES_PARQUET,
        columns=["district judge id", "judges_ids", "unique_id.1", "reversed"],
    )

    judge_iv, appellate_judge_stats = build_instrument(appellate_cases)
    iv_sample = build_iv_sample(panel_raw, judge_iv)

    results = run_all_variants(iv_sample)

    (OUT_TABLES / "tableD11_iv_estimates.tex").write_text(make_table_a6(results))
    (OUT_TABLES / "tableD12_iv_balance.tex").write_text(make_table_a7(results))

    # Robustness: instrument built only from panel assignments observed
    # before year t (see jp.models.iv.run_pre_t_variant docstring).
    pre_t_results = run_pre_t_variant(panel_raw)
    (OUT_TABLES / "tableD_pre_t_iv_estimates.tex").write_text(make_table_a6(pre_t_results))
    (OUT_TABLES / "tableD_pre_t_iv_balance.tex").write_text(make_table_a7(pre_t_results))

if __name__ == "__main__":
    main()