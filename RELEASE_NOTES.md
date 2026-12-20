# Release v1.1 — revision notes

## Scope

This release supports the R1 revision of PONE-D-26-53275. It contains only the five-classifier pipeline reported in the revised manuscript. Earlier exploratory scripts (v1.0) are retained in the `v1/` folder for provenance only; they are not part of the R1 pipeline. Stale intermediate datasets and archived pre-revision result directories are intentionally excluded.

## Methodological changes

- All feature screening, median imputation, and scaling are fitted on training rows only.
- Hyperparameters are selected with four expanding-window folds ending in 2024–25.
- XGBoost depth 2 is selected (mean validation log loss 0.9741); the v1 depth-3 configuration scores 0.9779; the v1-discarded 300-tree configuration scores 1.0273.
- The draw threshold is selected on 2024–25 with an explicit maximum 2-pp accuracy-loss constraint. An earlier criterion that maximized draw F1 selected a degenerate threshold and was replaced; the change and its timing are disclosed in the manuscript.
- Elo ratings after 1 September 2026 are extended from the last ClubElo snapshot by sequential updates on league results (K = 15, home advantage 50 points, selected on the 2024–25 window) and validated by back-tests against official ClubElo snapshots in the 2024–25 (tuning) and 2025–26 (check) windows (S2 Table G).
- Argmax, frozen-threshold, and inverse-frequency class-weighted decisions are compared.
- Calibration-in-the-large is separated from discrimination and full reliability assessment.
- Match-week cluster bootstrap and exact McNemar testing replace unsupported equivalence language.
- Closing-odds, pre-closing-odds, odds-only, and no-odds comparisons are reported.
- The final rolling-origin fold is asserted to reproduce the main 2025–26 analysis exactly.
- Six revised figures and S1/S2 source tables are included.

## Evaluation disclosure

The 2025–26 season was viewed during v1 development and is development-informed. The revised tuning protocol does not use it, but rerunning cannot erase that history. The 2026–27 check uses 548 completed matches through 23 November 2026 and is reported separately with its small-sample limitation.

## Data-quality correction

The post hoc odds-cleaning rule uses prices only. S2 Table D lists 41 affected market-match records: one warm-up closing over/under row, two 2025–26 1X2 rows, and 38 2025–26 pre-closing Asian-handicap rows.

## Persistent identifiers

- v1 (initial submission): <https://doi.org/10.5281/zenodo.23572874>
- v1.1 (this revision): archived on Zenodo. Zenodo assigns the DOI for this version when the release is published; it is reported on the corresponding Zenodo record and in the repository README.
