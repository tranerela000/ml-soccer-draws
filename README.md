# Soccer draw probabilities versus draw predictions — Release v1.1

Reproducibility package for PLOS ONE manuscript PONE-D-26-53275:

*Draw probabilities versus draw predictions in soccer: A multi-algorithm study of decision rules in five European leagues*

Authors: Jiaxiong Li and Can Wu (corresponding author).

This release contains the revised chronological preprocessing, expanding-window tuning, five-classifier analysis, decision-rule evaluation, figures, and supplementary source tables. It does **not** contain an LSTM or a hybrid model. The exploratory v1.0 scripts, which are not part of the R1 pipeline, are retained in the `v1/` folder for provenance only.

## Important evaluation disclosure

The 2025–26 season was inspected during v1 development. It was excluded from the revised preprocessing and hyperparameter-selection fits, but it is **development-informed**, not an untouched final test set. The 2026–27 evaluation uses 548 completed matches through 23 November 2026 and was not used for model or threshold selection. It is a small, incomplete-season external check.

## Use of AI tools

GLM (Z.ai) assisted with analysis-code development, manuscript preparation and editing, and figure/submission formatting during the initial submission. Claude (Anthropic) assisted with the revised analysis code, manuscript revision, figure generation, and preparation of supplementary and response materials for this revision. All data were obtained from the cited public sources; no data were generated or modified by either tool. The first author executed and checked the code, verified numerical results and figures against analysis outputs; the authors take full responsibility for the study design, analyses, interpretations, and article content.

## Contents

- `code/`: the seven pipeline scripts used for the revision (data build, Elo extension, tuning, shared model, analysis, figures, supplements).
- `data/R1_matches.csv`: unified match-level table, including engineered features.
- `data/R1_feature_families.json`: feature-family membership.
- `results/`: final CSV/JSON/NPY outputs used in the manuscript.
- `results/figures/`: six figures in PDF, PNG, and RGB/LZW 300-dpi TIFF, plus captions.
- `supplements/`: S1/S2 CSV source tables, readable Markdown versions, and formatted `S1_Table.xlsx` / `S2_Table.xlsx` workbooks.
- `requirements.txt`: exact package versions used for the final run.
- `LICENSE`: MIT license for the code and repository documentation.

## Environment

The final run used Python 3.14.2. From this directory:

```bash
python -m pip install -r requirements.txt
```

The random seed is 42. Preprocessing is fitted exclusively on training rows. Random forest uses all available CPU cores; numerical results and predictions are seeded.

## Run from the included unified data

Run scripts from the repository root so that local imports resolve:

```bash
python code/R1_tune.py
python code/R1_analysis.py
python code/R1_figures.py
```

`R1_tune.py` must run before `R1_analysis.py`. Tuning uses four expanding-window folds with validation seasons 2021–22 through 2024–25; neither 2025–26 nor 2026–27 is used to select hyperparameters. The selected configurations are asserted to match `R1_model.make_model`.

The analysis script regenerates the final result tables. The figure script regenerates all six figures and captions. The last rolling-origin fold is asserted to reproduce the main 2025–26 probabilities exactly.

## Regenerate the unified data and all supplements

Raw source files are not redistributed in this package. Download them from the cited public sources and preserve the following layout in a source directory outside this repository:

```text
R1_SOURCE_DIR/
├── footballdata_uk_2020_2025.csv
├── footballdata_uk_2025_26_full.csv
├── Matches.csv
├── EloRatings.csv
├── warmup_2019_20/
│   ├── E0.csv
│   ├── D1.csv
│   ├── SP1.csv
│   ├── F1.csv
│   └── I1.csv
└── external_2026_27/
    ├── E0.csv
    ├── D1.csv
    ├── SP1.csv
    ├── F1.csv
    ├── I1.csv
    └── elo_2026_27.csv
```

Set `R1_SOURCE_DIR` to that directory, then run:

```bash
# Git Bash, macOS, or Linux
export R1_SOURCE_DIR=/absolute/path/to/source
python code/R1_elo_extend.py
python code/R1_build_data.py
python code/R1_tune.py
python code/R1_analysis.py
python code/R1_figures.py
python code/R1_supplements.py
```

`R1_elo_extend.py` must run before `R1_build_data.py`: it writes `external_2026_27/elo_2026_27.csv`, which the data build consumes.

On Windows PowerShell, use `$env:R1_SOURCE_DIR="C:\absolute\path\to\source"` instead of `export`.

### Sources and terms

- Football-Data.co.uk: <https://www.football-data.co.uk>. Match results, statistics, and bookmaker prices remain subject to the provider's terms.
- Club Football Match Data on Kaggle: <https://www.kaggle.com/datasets/adamgbor/club-football-match-data-2000-2025>. The dataset is labelled 2000–2025; actual dates present in the files, not the label, determine coverage. The first author downloaded it approximately on 5 September 2026.
- ClubElo ratings redistributed through that dataset: <https://clubelo.com>.
- Initial-submission archive: <https://doi.org/10.5281/zenodo.23572874>.
- Revised archive (v1.1): <https://doi.org/10.5281/zenodo.25440704>.
- GitHub repository: <https://github.com/tranerela000/ml-soccer-draws>.

The v1 DOI identifies the initial submission; the v1.1 DOI identifies this revised analysis.

## Data and feature audit

- Warm-up 2019–20: 1,725 matches, used only for earlier-date historical features.
- Main training 2020–21 through 2024–25: 8,982 matches.
- Development-informed 2025–26: 1,752 matches, 446 draws.
- External completed 2026–27 matches: 548 matches, 126 draws.
- Features: 89 total — 58 odds, four Elo, 22 recent form, five head-to-head.
- Elo coverage: 100% in every period. In 2026–27, 99 matches use match-level records and 449 use ratings extended from the 1 September 2026 ClubElo snapshot by sequential Elo updates on league results (K = 15, home advantage 50 points, selected on the 2024–25 window), validated by back-tests against official ClubElo snapshots in the 2024–25 (tuning) and 2025–26 (check) windows (S2 Table G).
- Odds cleaning is a disclosed post hoc correction using prices only. It affects two 2025–26 1X2 rows, 38 2025–26 pre-closing Asian-handicap rows, and one warm-up closing over/under row. S2 Table D identifies every affected match.

See `supplements/S1_*.md`, `supplements/S2_*.md`, `supplements/S1_Table.xlsx`, and `supplements/S2_Table.xlsx` for the audit, model settings, tuning results, selected-versus-pre-tuning results, affected matches, software versions, and random baselines.

## Figure files

Each figure is provided as PDF, PNG, and TIFF. TIFF files are RGB with LZW compression at 300 dpi. All captions include the AI-assistance disclosure. Values are read from the final result files; AI tools did not generate or alter data.
