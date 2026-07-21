Code to reproduce the results from the paper The Determinants of Judicial Promotion: Politics, Prestige, and Performance.

File overview and instructions:

Set up the environment with `pip install -r requirements.txt`, then run `pip install -e .` from the repository root so the `jp` package (under `src/jp/`) can be imported by the scripts.

Download `panel_hazard.parquet` and place it inside `./data/`, and download `appellate_cases.parquet` and place it inside `./data/iv/` (both available upon request from slera@mit.edu). Scripts are run from the repository root and read directly from these paths. Once the data is in place, all scripts below can be executed to reproduce our results; they do not depend on one another and can be run in any order.

Inside `src/jp/` we store the shared code used by every script below: `models/hazard.py` and `models/hazard_frame.py` fit the discrete-time hazard model and prepare the judge-year panel for estimation, `models/iv.py` builds the panel-harshness instrument and the IV regressions, `pipeline/time_invariant_features.py` constructs the judge-year risk panel, and `utils/` holds shared formatting, text-normalization, and table-writing helpers.

Inside `scripts/main_text/01_descriptives.py` we produce the summary statistics for the judge-year panel (Table 1).

Inside `scripts/main_text/02_main_model.py` we fit the main discrete-time hazard model of promotion (Table 2).

Inside `scripts/main_text/03_party_interactions.py` we test whether behavioral and performance signals are weighted differently under Democratic versus Republican presidents (Table 3).

Inside `scripts/main_text/04_elite_mechanisms.py` we test the mechanisms behind the elite law school and clerkship effects, including tenure interactions, early-career behavior, promotion effects within the elite subsample, and citation-centrality mediation (Table 4 and the corresponding appendix tables).

Inside `scripts/appendix/05_iv_analysis.py` we run the instrumental-variables analysis of reversal rates, using panel harshness as an instrument, including the pre-t robustness check.

Inside `scripts/appendix/06_cgp_replication.py` we replicate the judge-level comparison in Choi, Gulati and Posner (2015).

Reach out to slera@mit.edu in case of issues.
