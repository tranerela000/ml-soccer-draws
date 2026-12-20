"""
Expanding-window hyperparameter selection, using pre-2025-26 seasons only.

Folds: validation season 2021-22, 2022-23, 2023-24, 2024-25, each predicted by a model trained on all
earlier seasons from 2020-21. Each candidate is scored by mean validation log loss; the lowest wins.
The 2025-26 test season and 2026-27 external matches are used only after selection, to check whether
the selected configuration changes any reported conclusion relative to the pre-tuning configuration.
"""
import itertools
import time

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

import R1_model as M

FOLDS = ['2021-22', '2022-23', '2023-24', '2024-25']
OUT = M.RESULTS

# Configurations used before this selection; for XGBoost this is also the v1 reference model.
PRE_TUNING = {
    'Logistic regression': {'clf__C': 1.0},
    'Random forest': {'max_depth': 8, 'min_samples_leaf': 20},
    'LightGBM': {'n_estimators': 200, 'max_depth': 3, 'num_leaves': 7},
    'MLP': {'clf__alpha': 0.05, 'clf__hidden_layer_sizes': (32, 16)},
    M.REFERENCE: {'n_estimators': 100, 'max_depth': 3},
}

# Lightly regularised configuration compared against the v1 reference during v1 development and discarded.
V1_DISCARDED_XGB = {'n_estimators': 300, 'max_depth': 5, 'learning_rate': 0.05, 'subsample': 0.8,
                    'colsample_bytree': 0.8, 'reg_alpha': 0.5, 'reg_lambda': 1.0, 'min_child_weight': 1}


def grid(**axes):
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*axes.values())]


CANDIDATES = {
    'Logistic regression': grid(clf__C=[0.01, 0.1, 1.0]),
    'Random forest': grid(max_depth=[6, 8, 12], min_samples_leaf=[20, 50]),
    'LightGBM': [dict(n_estimators=n, max_depth=d, num_leaves=l)
                 for n in (100, 200, 400) for d, l in ((3, 7), (5, 31))],
    'MLP': grid(clf__alpha=[0.01, 0.05, 0.5], clf__hidden_layer_sizes=[(32, 16), (64, 32)]),
    M.REFERENCE: grid(n_estimators=[100, 300], max_depth=[2, 3, 5]) + [V1_DISCARDED_XGB],
}


def build(name, params):
    return M.make_model(name).set_params(**params)


def label(params):
    return ', '.join(f'{k.replace("clf__", "")}={v}' for k, v in params.items())


def is_current(name, params):
    current = M.make_model(name).get_params()
    return all(current[k] == v for k, v in params.items())


def metrics(y, p):
    pred = p.argmax(1)
    d = y == 1
    return {'log_loss': log_loss(y, np.clip(p, 1e-12, 1), labels=[0, 1, 2]),
            'accuracy': (pred == y).mean(), 'draw_recall': ((pred == 1) & d).sum() / d.sum(),
            'n_pred_draw': int((pred == 1).sum()), 'mean_pred_draw': p[:, 1].mean(), 'observed_draw': d.mean()}


def main():
    df, families = M.load()
    features = M.feature_sets(families)['all']
    folds = []
    for s in FOLDS:
        tr, va = M.season_split(df, s)
        Xtr, Xva, _ = M.preprocess(tr, va, features)
        folds.append((s, Xtr, tr['y'].to_numpy(), Xva, va['y'].to_numpy()))

    rows = []
    for name, cands in CANDIDATES.items():
        for params in cands:
            t0 = time.time()
            for s, Xtr, ytr, Xva, yva in folds:
                p = build(name, params).fit(Xtr, ytr).predict_proba(Xva)
                rows.append({'model': name, 'config': label(params), 'pre_tuning': params == PRE_TUNING[name],
                             'v1_discarded': params is V1_DISCARDED_XGB, 'fold': s, **metrics(yva, p)})
            cv = pd.DataFrame(rows[-len(folds):])
            print(f'{name:22s} {label(params):70s} logloss {cv["log_loss"].mean():.4f} '
                  f'acc {100 * cv["accuracy"].mean():.2f}% recall {100 * cv["draw_recall"].mean():.2f}% '
                  f'({time.time() - t0:.0f}s)', flush=True)
    cv = pd.DataFrame(rows)
    cv.to_csv(OUT / 'R1_tuning_cv_folds.csv', index=False, encoding='utf-8-sig')
    summ = (cv.groupby(['model', 'config', 'pre_tuning', 'v1_discarded'], sort=False)
              [['log_loss', 'accuracy', 'draw_recall', 'n_pred_draw', 'mean_pred_draw']].mean().reset_index())
    summ['selected'] = summ.groupby('model')['log_loss'].transform('min') == summ['log_loss']
    summ.to_csv(OUT / 'R1_tuning_cv_summary.csv', index=False, encoding='utf-8-sig')

    print('\nSelected vs pre-tuning configuration, then applied to 2025-26 and 2026-27')
    out = []
    for name, cands in CANDIDATES.items():
        s = summ[summ['model'] == name].reset_index(drop=True)
        sel = cands[int(s['log_loss'].idxmin())]
        assert is_current(name, sel), f'{name}: selected {sel} differs from R1_model.make_model'
        configs = {'selected': sel}
        if sel != PRE_TUNING[name]:
            configs['pre_tuning'] = PRE_TUNING[name]
        for role, params in configs.items():
            for season in ('2025-26', '2026-27'):
                tr, te = M.season_split(df, season)
                Xtr, Xte, _ = M.preprocess(tr, te, features)
                p = build(name, params).fit(Xtr, tr['y'].to_numpy()).predict_proba(Xte)
                m = M.evaluate(te['y'].to_numpy(), p, M.train_base_rate(tr))
                out.append({'model': name, 'role': role, 'config': label(params), 'season': season, **M.flat(m)})
                print(f'  {name:22s} {role:10s} {season} acc {100 * m["accuracy"]:.2f}% draws {m["draw_tp"]}/'
                      f'{m["n_draws"]} (pred {m["n_pred_draw"]}) P(D) {m["mean_pred_draw"]:.3f} vs '
                      f'{m["observed_draw"]:.3f} slope {m["calib_slope"]:.2f} logloss {m["log_loss"]:.4f} '
                      f'AUC_D {m["auc_draw"]:.3f}', flush=True)
    pd.DataFrame(out).to_csv(OUT / 'R1_tuning_selected_vs_pre_tuning.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
