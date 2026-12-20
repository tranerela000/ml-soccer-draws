"""Build reproducible source tables for S1/S2 from the final R1 data and outputs."""
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

import R1_build_data as B
import R1_model as M

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / 'supplements'
RESULTS = HERE / 'results'
OUT.mkdir(exist_ok=True)


def write_csv(name, frame):
    frame.to_csv(OUT / name, index=False, encoding='utf-8-sig')


def markdown(name, title, frame, notes=()):
    def cell(value):
        if pd.isna(value):
            return ''
        return str(value).replace('|', '\\|').replace('\n', ' ')

    lines = [f'# {title}', '']
    lines.extend(f'{note}\n' for note in notes)
    lines.extend(['', '| ' + ' | '.join(map(str, frame.columns)) + ' |',
                  '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |'])
    lines.extend('| ' + ' | '.join(cell(v) for v in row) + ' |' for row in frame.itertuples(index=False, name=None))
    lines.append('')
    (OUT / name).write_text('\n'.join(lines), encoding='utf-8')


def _scalar(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and pd.isna(value):
        return None
    return value


def _write_frame(ws, frame):
    ws.append([str(c) for c in frame.columns])
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill('solid', fgColor='DDEBF7')
    for row in frame.itertuples(index=False, name=None):
        ws.append([_scalar(v) for v in row])
    ws.freeze_panes = 'A2'
    for idx, col in enumerate(frame.columns, start=1):
        width = max([len(str(col))] + [len(str(v)) for v in frame[col].head(200)])
        ws.column_dimensions[get_column_letter(idx)].width = min(max(10, width + 2), 80)


def write_workbook(name, readme_rows, sheets):
    path = OUT / name
    wb = Workbook()
    ws = wb.active
    ws.title = 'Readme'
    _write_frame(ws, pd.DataFrame(readme_rows, columns=['Item', 'Description']))
    for sheet, csv_name in sheets:
        _write_frame(wb.create_sheet(sheet), pd.read_csv(OUT / csv_name, encoding='utf-8-sig'))
    wb.save(path)
    verify_workbook(path, sheets)
    return path


def verify_workbook(path, sheets):
    for sheet, csv_name in sheets:
        frame = pd.read_csv(OUT / csv_name, encoding='utf-8-sig')
        got = pd.read_excel(path, sheet_name=sheet, engine='openpyxl')
        assert list(got.columns) == [str(c) for c in frame.columns], (sheet, 'columns')
        assert got.shape == frame.shape, (sheet, 'shape', got.shape, frame.shape)
        for col in frame.columns:
            expected = frame[col]
            observed = got[col]
            if pd.api.types.is_numeric_dtype(expected) and not pd.api.types.is_bool_dtype(expected):
                assert np.allclose(observed.astype(float), expected.astype(float),
                                   rtol=0, atol=1e-12, equal_nan=True), (sheet, col, 'values')
            else:
                assert (observed.fillna('').astype(str).tolist()
                        == expected.fillna('').astype(str).tolist()), (sheet, col, 'text')
    print(f'Verified {path.name}: {len(sheets)} data sheets match their CSV sources row for row')


def affected_rows():
    sources = [
        ('warmup', B.load_fd(B.league_files('warmup_2019_20'), 'warmup')),
        ('test', B.load_fd([B.DATA / 'footballdata_uk_2025_26_full.csv'], 'test')),
        ('external', B.load_fd(B.league_files('external_2026_27'), 'external')),
    ]
    rows = []
    for period, d in sources:
        for market, sfx in B.ODDS_MARKETS.items():
            avg = d[[f'Avg{s}' for s in sfx]]
            ratio = (d[[f'Max{s}' for s in sfx]].to_numpy() / avg.to_numpy()).max(axis=1)
            overround = (1.0 / avg).sum(axis=1, min_count=len(sfx))
            bad_ratio = pd.Series(ratio > 2, index=d.index)
            bad_overround = pd.Series(overround < 1, index=d.index)
            for i in d.index[bad_ratio | bad_overround]:
                r = d.loc[i]
                criteria = []
                if bad_ratio.loc[i]:
                    criteria.append('best price > 2 x market average')
                if bad_overround.loc[i]:
                    criteria.append('negative market-average overround')
                rows.append({
                    'period': period, 'market': market, 'criterion': '; '.join(criteria),
                    'Div': r['Div'], 'Date': r['Date'].date().isoformat(),
                    'HomeTeam': r['HomeTeam'], 'AwayTeam': r['AwayTeam'], 'FTR': r['FTR'],
                })
    out = pd.DataFrame(rows).sort_values(['period', 'Date', 'Div', 'market']).reset_index(drop=True)
    assert len(out) == 41
    assert len(out[out.period == 'test']) == 40
    return out


def model_settings():
    common = [
        ('All models', 'Features', '89 chronological pre-match features'),
        ('All models', 'Feature screening', 'Training missingness <= 50%'),
        ('All models', 'Imputation', 'Training median, fitted per temporal split'),
        ('All models', 'Random seed', 42),
        ('All models', 'Evaluation classes', 'H=0, D=1, A=2'),
        ('Logistic regression', 'Solver / max_iter / tol', 'lbfgs / 5000 / 0.0001'),
        ('Logistic regression', 'C / penalty / class_weight', '0.01 / L2 (scikit-learn default) / None'),
        ('Logistic regression', 'Scaling', 'StandardScaler fitted on training rows'),
        ('Random forest', 'n_estimators / max_depth', '300 / 6'),
        ('Random forest', 'min_samples_leaf / min_samples_split', '50 / 2'),
        ('Random forest', 'max_features / criterion / bootstrap', 'sqrt / gini / True'),
        ('Random forest', 'Probability aggregation', 'Mean leaf class frequencies'),
        ('Random forest', 'n_jobs / oob_score', '-1 / False'),
        ('LightGBM', 'n_estimators / max_depth / num_leaves', '100 / 3 / 7'),
        ('LightGBM', 'learning_rate / objective', '0.05 / automatic multiclass'),
        ('LightGBM', 'subsample / subsample_freq', '0.7 / 1'),
        ('LightGBM', 'colsample_bytree', 0.5),
        ('LightGBM', 'reg_alpha / reg_lambda', '0.0 / 5.0'),
        ('LightGBM', 'min_child_samples / min_child_weight', '20 / 0.001'),
        ('LightGBM', 'min_split_gain / boosting_type', '0.0 / gbdt'),
        ('MLP', 'hidden_layer_sizes / alpha', '(32, 16) / 0.5'),
        ('MLP', 'solver / activation', 'adam / relu'),
        ('MLP', 'batch_size / learning_rate_init', 'auto / 0.001'),
        ('MLP', 'max_iter / n_iter_no_change / tol', '500 / 10 / 0.0001'),
        ('MLP', 'early_stopping / validation_fraction', 'True / 0.1'),
        ('MLP', 'Adam beta_1 / beta_2 / epsilon', '0.9 / 0.999 / 1e-8'),
        ('MLP', 'Scaling', 'StandardScaler fitted on training rows'),
        ('XGBoost (reference)', 'n_estimators / max_depth / learning_rate', '100 / 2 / 0.05'),
        ('XGBoost (reference)', 'objective / tree_method / eval_metric', 'multi:softprob / hist / mlogloss'),
        ('XGBoost (reference)', 'subsample / colsample_bytree', '0.7 / 0.5'),
        ('XGBoost (reference)', 'reg_alpha / reg_lambda / min_child_weight', '1.0 / 5.0 / 20'),
        ('XGBoost (reference)', 'early_stopping_rounds / n_jobs', 'None / 1'),
        ('Class-weighted variant', 'Weights', '1 / (3 x training class frequency), applied to samples'),
    ]
    return pd.DataFrame(common, columns=['model', 'setting', 'value'])


def software():
    packages = ['numpy', 'pandas', 'scipy', 'scikit-learn', 'xgboost', 'lightgbm', 'matplotlib', 'Pillow', 'openpyxl']
    rows = [('Python', platform.python_version())]
    rows += [(p, version(p)) for p in packages]
    return pd.DataFrame(rows, columns=['software', 'version'])


def main():
    df, families = M.load()
    cohorts = []
    for period, g in df.groupby('period', sort=False):
        cohorts.append({
            'period': period, 'matches': len(g), 'draws': int((g.FTR == 'D').sum()),
            'draw_rate': (g.FTR == 'D').mean(), 'start': g.Date.min().date().isoformat(),
            'end': g.Date.max().date().isoformat(), 'elo_coverage': g.HomeElo.notna().mean(),
        })
    cohorts = pd.DataFrame(cohorts)
    write_csv('S1_cohorts.csv', cohorts)
    markdown('S1_cohorts.md', 'S1 Table A. Chronological cohorts', cohorts,
             ['Warm-up matches are used only to construct earlier-date historical features.',
              'The main model for 2026-27 is refitted on all available seasons through 2025-26.'])

    seasons = []
    for (period, season), g in df.groupby(['period', 'Season'], sort=False):
        seasons.append({'period': period, 'season': season, 'matches': len(g),
                        'draws': int((g.FTR == 'D').sum()), 'draw_rate': (g.FTR == 'D').mean()})
    seasons = pd.DataFrame(seasons)
    write_csv('S1_season_audit.csv', seasons)
    markdown('S1_season_audit.md', 'S1 Table B. Matches by source period and season', seasons,
             ['The 221 warm-up matches dated in 2020-21 are excluded from the 1,826-match 2020-21 training cohort.'])

    league = (df.groupby(['Div', 'Season']).size().unstack(fill_value=0).reset_index())
    write_csv('S1_matches_by_league_season.csv', league)
    markdown('S1_matches_by_league_season.md', 'S1 Table C. Match counts by league and season', league,
             ['The 2026-27 column contains completed matches only, through 23 November 2026.'])

    missing = pd.read_csv(RESULTS / 'R1_missingness_by_feature.csv')
    write_csv('S1_missingness_by_feature.csv', missing)
    markdown('S1_missingness_by_feature.md', 'S1 Table F. Feature-level missingness for all candidate features', missing,
             ['Values are the proportion of matches in each period with a missing value for that feature.',
              'Rows cover all 89 final candidate features before training-based dropping.'])
    family = missing.groupby('family', as_index=False)[['missing_train', 'missing_test', 'missing_external']].mean()
    write_csv('S1_missingness_by_family.csv', family)
    markdown('S1_missingness_by_family.md', 'S1 Table D. Mean feature-level missingness by family', family,
             ['Missingness is computed after odds cleaning and feature construction.',
              'Elo coverage is 100% in every period; no Elo values are imputed in the final data.'])

    sources = pd.DataFrame([
        {'source': 'Football-Data.co.uk', 'content': 'Match results and bookmaker prices',
         'access_date': '2026-10-06 for the 2020-21 to 2025-26 files and 2026-11-28 for the 2019-20 warm-up and 2026-27 files (local file timestamps)',
         'url': 'https://www.football-data.co.uk', 'terms': 'Provider terms apply'},
        {'source': 'Club Football Match Data (Kaggle)', 'content': 'Matches.csv and EloRatings.csv',
         'access_date': 'Approximately 2026-09-05', 'url': 'https://www.kaggle.com/datasets/adamgbor/club-football-match-data-2000-2025',
         'terms': 'Dataset labelled MIT; source-specific terms still apply'},
        {'source': 'ClubElo via Kaggle dataset', 'content': 'Elo snapshots',
         'access_date': 'Approximately 2026-09-05', 'url': 'https://clubelo.com',
         'terms': 'Accessed through the cited Kaggle redistribution'},
    ])
    write_csv('S1_sources.csv', sources)
    markdown('S1_sources.md', 'S1 Table E. Data sources and access information', sources,
             ['The dataset label 2000-2025 is not used to infer actual date coverage.',
              'The authors had no privileged access to these sources.'])

    settings = model_settings()
    write_csv('S2_model_settings.csv', settings)
    markdown('S2_model_settings.md', 'S2 Table A. Fixed model settings', settings,
             ['Settings not varied in tuning are shown. The complete executable definitions are in code/R1_model.py.'])

    elo = pd.read_csv(RESULTS / 'R1_elo_extension_validation.csv')
    write_csv('S2_elo_extension.csv', elo)
    markdown('S2_elo_extension.md', 'S2 Table G. Validation of the Elo extension used for 2026-27', elo,
             ['ClubElo ratings after the last official snapshot (2026-09-01) were extended by sequential Elo updates on league results using K = 15 and a home advantage of 50 points, chosen by minimum mean absolute error on the six 2024-25 snapshots.',
              'The six 2025-26 snapshots are a chronological check and were not used for selection.',
              'Errors are in Elo points against the next official snapshot; the carry-forward column shows the error of holding ratings unchanged.',
              'Cup and continental matches are not used in the extension.'])

    tuning = pd.read_csv(RESULTS / 'R1_tuning_cv_summary.csv')
    write_csv('S2_tuning_summary.csv', tuning)
    markdown('S2_tuning_summary.md', 'S2 Table B. Expanding-window tuning summary', tuning,
             ['Four folds use validation seasons 2021-22 through 2024-25. Lowest mean log loss is selected within each model.',
              'The v1_discarded configuration was examined during v1 development and re-evaluated here without using 2025-26 for selection.'])

    selected = pd.read_csv(RESULTS / 'R1_tuning_selected_vs_pre_tuning.csv')
    write_csv('S2_selected_vs_pre_tuning.csv', selected)
    markdown('S2_selected_vs_pre_tuning.md', 'S2 Table C. Selected versus pre-tuning configurations', selected,
             ['2025-26 is development-informed. 2026-27 is a subsequent, previously unused temporal check.'])

    cleaning = affected_rows()
    write_csv('S2_odds_cleaning_affected_matches.csv', cleaning)
    markdown('S2_odds_cleaning_affected_matches.md', 'S2 Table D. Matches affected by the post hoc odds-cleaning rule', cleaning,
             ['A market is blanked when its best price exceeds twice the market average or the reciprocal market-average prices sum to less than one.',
              'Outcomes are displayed only to identify the match and were not used by the cleaning rule.'])

    soft = software()
    write_csv('S2_software.csv', soft)
    markdown('S2_software.md', 'S2 Table E. Software versions', soft)

    random = pd.read_csv(RESULTS / 'R1_random_baselines.csv')
    write_csv('S2_random_baselines.csv', random)
    markdown('S2_random_baselines.md', 'S2 Table F. Random classification baselines', random,
             ['These baselines illustrate why recall alone is insufficient; they are not competing predictive models.'])

    s1_sheets = [
        ('A Cohorts', 'S1_cohorts.csv'),
        ('B Season audit', 'S1_season_audit.csv'),
        ('C Matches by league', 'S1_matches_by_league_season.csv'),
        ('D Missingness family', 'S1_missingness_by_family.csv'),
        ('E Sources', 'S1_sources.csv'),
        ('F Missingness feature', 'S1_missingness_by_feature.csv'),
    ]
    write_workbook('S1_Table.xlsx', [
        ('Supplement', 'S1 Table: cohort and data-source audit'),
        ('Manuscript', 'PONE-D-26-53275, revision R1'),
        ('Workbook provenance', 'This workbook and every sheet in it are written by code/R1_supplements.py from the CSV source tables listed below; the script re-reads each sheet and verifies it against its CSV after writing.'),
        ('Sheet map', 'A Cohorts; B Season audit; C Matches by league; D Missingness family; E Sources; F Missingness feature'),
        ('A Cohorts', 'Warm-up 2019-20; training 2020-21 to 2024-25; development-informed test 2025-26; external 2026-27 completed matches through 2026-11-23.'),
        ('B Season audit', 'Match and draw counts by source period and season, including the 221 warm-up matches dated in 2020-21.'),
        ('C Matches by league', 'Match counts by league (E0, D1, SP1, F1, I1) and season.'),
        ('D Missingness family', 'Mean feature-level missingness by feature family in the training, test, and external periods.'),
        ('E Sources', 'Data sources, access dates, and access terms.'),
        ('F Missingness feature', 'Missingness for all 89 final candidate features before training-based dropping.'),
        ('Important disclosure', 'The 2025-26 season was excluded from the revised fits but was inspected during v1 development; it is development-informed, not an untouched final test set.'),
        ('Missingness units', 'Values are proportions of matches in the stated period.'),
        ('Elo', 'Coverage is complete in every period after the documented extension; no Elo values are imputed in the final data.'),
        ('CSV sources', 'S1_cohorts.csv; S1_season_audit.csv; S1_matches_by_league_season.csv; S1_missingness_by_family.csv; S1_sources.csv; S1_missingness_by_feature.csv'),
    ], s1_sheets)

    s2_sheets = [
        ('A Model settings', 'S2_model_settings.csv'),
        ('B Tuning summary', 'S2_tuning_summary.csv'),
        ('C Selected vs pre-tuning', 'S2_selected_vs_pre_tuning.csv'),
        ('D Odds cleaning', 'S2_odds_cleaning_affected_matches.csv'),
        ('E Software', 'S2_software.csv'),
        ('F Random baselines', 'S2_random_baselines.csv'),
        ('G Elo extension', 'S2_elo_extension.csv'),
    ]
    write_workbook('S2_Table.xlsx', [
        ('Supplement', 'S2 Table: model settings, tuning, and robustness details'),
        ('Manuscript', 'PONE-D-26-53275, revision R1'),
        ('Workbook provenance', 'This workbook and every sheet in it are written by code/R1_supplements.py from the CSV source tables listed below; the script re-reads each sheet and verifies it against its CSV after writing.'),
        ('Sheet map', 'A Model settings; B Tuning summary; C Selected vs pre-tuning; D Odds cleaning; E Software; F Random baselines; G Elo extension'),
        ('A Model settings', 'Fixed settings not varied in tuning; the complete executable definitions are in code/R1_model.py.'),
        ('B Tuning summary', 'Expanding-window validation seasons 2021-22 to 2024-25; selection by minimum mean validation log loss.'),
        ('C Selected vs pre-tuning', 'Selected configurations and the previously used pre-tuning configurations, evaluated on 2025-26 and 2026-27.'),
        ('D Odds cleaning', 'Post hoc data-quality correction; one row per affected market-match. Outcomes were not used to define the rule.'),
        ('E Software', 'Python and package versions used for the final run.'),
        ('F Random baselines', '2,000 simulations; class probabilities are listed in H, D, A order.'),
        ('G Elo extension', 'ClubElo ratings after 1 September 2026 were extended by sequential Elo updates on league results (K = 15; home advantage = 50 points), chosen by minimum mean absolute error on the six 2024-25 snapshots. The six 2025-26 snapshots are a chronological check and were not used for selection. Errors are in Elo points; the carry-forward column shows the error of holding ratings unchanged. Cup and continental matches are not used.'),
        ('Affected records', '41 market-match records: 1 warm-up closing over/under, 1 test closing 1X2, 1 test pre-closing 1X2, and 38 test pre-closing Asian-handicap rows.'),
        ('CSV sources', 'S2_model_settings.csv; S2_tuning_summary.csv; S2_selected_vs_pre_tuning.csv; S2_odds_cleaning_affected_matches.csv; S2_software.csv; S2_random_baselines.csv; S2_elo_extension.csv'),
    ], s2_sheets)

    print(f'Wrote 13 CSV source tables, 13 Markdown tables, and 2 Excel workbooks to {OUT}')
    print('Odds cleaning rows by period/market:')
    print(cleaning.groupby(['period', 'market']).size().to_string())


if __name__ == '__main__':
    main()
