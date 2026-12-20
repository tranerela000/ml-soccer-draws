## Fig1_confusion_matrices

Fig 1. Confusion matrices for the five classifiers under argmax. Cells show counts and row percentages. H, D, and A denote home win, draw, and away win. Draws were the actual outcome in 446 matches, yet models predicted draws only 41–216 times. Source: R1_confusion_matrices.csv. Figure produced by Python code written with assistance from Claude (Anthropic); plotted values are read directly from the analysis output files.

## Fig2_draw_reliability

Fig 2. Draw reliability for the XGBoost reference in 1,752 matches from 2025–26. Ten equal-frequency bins (about 175 matches each) are shown with 95% Wilson intervals. The calibration-in-the-large is close to the observed rate, but this aggregate agreement does not establish conditional calibration or strong discrimination (draw AUC = 0.579). Source: R1_reliability_draw_reference.csv. Figure produced by Python code written with assistance from Claude (Anthropic); plotted values are read directly from the analysis output files.

## Fig3_draw_probability_distribution

Fig 3. Distribution of XGBoost draw probabilities by observed outcome in 2025–26. Medians were 0.282 for draws and 0.268 for other outcomes; the distributions overlap substantially. The dashed line is the training draw rate, not a decision threshold. Sources: R1_test_probs_reference.npy and R1_matches.csv. Figure produced by Python code written with assistance from Claude (Anthropic); plotted values are read directly from the analysis output files.

## Fig4_decision_operating_surface

Fig 4. Decision-rule operating surface for XGBoost probabilities on 2025–26. The grey curve varies the draw threshold from 0.20 to 0.40; argmax, the validation-selected threshold (0.315), and class-weighted argmax are marked. Increasing draw recall reduces accuracy and, beyond the selected threshold, precision. The threshold was selected on 2024–25 to maximise recall subject to an accuracy loss of at most 2 percentage points. Sources: R1_test_threshold_surface.csv and R1_decision_rules.csv. Figure produced by Python code written with assistance from Claude (Anthropic); plotted values are read directly from the analysis output files.

## Fig5_rolling_origin

Fig 5. Expanding-window XGBoost results by validation season. Left: argmax draw recall with 95% Wilson intervals and hit counts. Right: mean predicted minus observed draw rate in percentage points. The final fold is identical to the main 2025–26 analysis; earlier folds use only seasons available at the time. The figure is descriptive and does not establish a monotonic temporal trend. Source: R1_rolling_origin.csv. Figure produced by Python code written with assistance from Claude (Anthropic); plotted values are read directly from the analysis output files.

## Fig6_external_rule_comparison

Fig 6. Frozen XGBoost decision rules in the development-informed 2025–26 season and the external 2026–27 check. Bars show overall accuracy and draw recall; error bars show 95% Wilson intervals. Threshold recall decreased from 21.30% (95% CI 17.75–25.34) to 9.52% (5.53–15.91), whereas class-weighted argmax yielded 37.44% (33.08–42.02) and 31.75% (24.26–40.31) with lower accuracy and upward-biased mean draw probabilities. Sources: R1_decision_rules.csv and R1_external_2026_27.csv. Figure produced by Python code written with assistance from Claude (Anthropic); plotted values are read directly from the analysis output files.
