"""
Step 3 of the R1 pipeline: every analysis reported in the revised manuscript.

All probabilities come from R1_model.fit_predict, so analyses that share (train rows, test rows,
features, model) are identical by construction. Decision rules are chosen on the 2024-25 validation
season only. The 2026-27 external check is evaluated once, after everything else is fixed.
"""
import json
import platform

import lightgbm
import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

import R1_model as M

OUT = M.RESULTS
LEAGUES = {'E0': 'Premier League', 'D1': 'Bundesliga', 'SP1': 'La Liga', 'F1': 'Ligue 1', 'I1': 'Serie A'}
ROLLING_SEASONS = ['2021-22', '2022-23', '2023-24', '2024-25', '2025-26']
TAU_GRID = np.round(np.arange(0.20, 0.4001, 0.005), 3)
MAX_ACC_DROP = 0.02  # decision-rule objective: max validation draw recall with accuracy loss <= 2 pp vs argmax
N_SIM = 2000


def section(title):
    print(f'\n{"=" * 78}\n{title}\n{"=" * 78}', flush=True)


def line(label, m):
    lo, hi = m['recall_ci']
    print(f'  {label:32s} n={m["n"]:5d} acc {100 * m["accuracy"]:.2f}% | draws {m["draw_tp"]}/{m["n_draws"]} '
          f'(pred {m["n_pred_draw"]}) recall {100 * m["draw_recall"]:.2f}% [{100 * lo:.2f}, {100 * hi:.2f}] | '
          f'P(D) {m["mean_pred_draw"]:.3f} vs {m["observed_draw"]:.3f} | slope {m["calib_slope"]:.2f} | '
          f'BSS {m["BSS_draw_vs_base"]:+.4f} | logloss {m["log_loss"]:.4f} | AUC_D {m["auc_draw"]:.3f}', flush=True)


def save(rows, name):
    pd.DataFrame(rows).to_csv(OUT / name, index=False, encoding='utf-8-sig')


def odds_eval(test, base, kind='close'):
    p = M.odds_probs(test, kind)
    ok = ~np.isnan(p).any(axis=1)
    return M.evaluate(test['y'].to_numpy()[ok], p[ok], base), ok, p


def recall(pred, y):
    d = y == 1
    return ((pred == 1) & d).sum() / d.sum() if d.any() else np.nan


def write_settings():
    settings = {
        'software': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                     'scipy': scipy.__version__, 'scikit-learn': sklearn.__version__,
                     'xgboost': xgboost.__version__, 'lightgbm': lightgbm.__version__},
        'seed': M.SEED,
        'preprocessing': 'features with >50% missing in training rows dropped; remaining gaps filled with '
                         'training medians; LR and MLP standardised with training mean/SD (inside the pipeline)',
        'models': {},
    }
    for name in M.MODELS:
        model = M.make_model(name)
        est = model.named_steps['clf'] if hasattr(model, 'named_steps') else model
        settings['models'][name] = {'class': type(est).__name__,
                                    'params': {k: v for k, v in est.get_params().items()
                                               if isinstance(v, (int, float, str, bool, tuple, type(None)))}}
    (OUT / 'R1_model_settings.json').write_text(json.dumps(settings, indent=1, default=str), encoding='utf-8')
    print(json.dumps(settings['software']), f'seed {M.SEED}')


def data_audit(df, sets):
    d = df[df['period'] != 'warmup']
    d.pivot_table(index='Div', columns='Season', values='y', aggfunc='size').to_csv(
        OUT / 'R1_data_audit_matches_per_league_season.csv', encoding='utf-8-sig')
    fam = json.loads((M.DATA / 'R1_feature_families.json').read_text(encoding='utf-8'))
    rows = []
    for f, cols in fam.items():
        for c in cols:
            rows.append({'family': f, 'feature': c,
                         **{f'missing_{p}': d.loc[d['period'] == p, c].isna().mean() for p in ('train', 'test', 'external')}})
    miss = pd.DataFrame(rows)
    miss.to_csv(OUT / 'R1_missingness_by_feature.csv', index=False, encoding='utf-8-sig')
    print(miss.groupby('family')[['missing_train', 'missing_test', 'missing_external']].mean().mul(100).round(2).to_string())
    print(d.groupby('period')['elo_source'].value_counts().to_string())


def main_analysis(df, sets):
    train, test = M.season_split(df, '2025-26')
    base = M.train_base_rate(train)
    y = test['y'].to_numpy()
    print(f'train {len(train)} ({train["Date"].min().date()} to {train["Date"].max().date()}), '
          f'test {len(test)} ({test["Date"].min().date()} to {test["Date"].max().date()}), train draw rate {base:.4f}')
    probs, rows = {}, []
    for name in M.MODELS:
        p, ptr, keep = M.fit_predict(name, train, test, sets['all'])
        probs[name] = p
        m = M.evaluate(y, p, base)
        line(name, m)
        rows.append({'model': name, 'n_features': len(keep),
                     'train_accuracy': (ptr.argmax(1) == train['y'].to_numpy()).mean(), **M.flat(m)})
    for kind in ('close', 'pre'):
        m, _, _ = odds_eval(test, base, kind)
        line(f'Bookmaker favourite ({kind})', m)
        rows.append({'model': f'Bookmaker favourite ({kind})', **M.flat(m)})
    save(rows, 'R1_main.csv')
    np.save(OUT / 'R1_test_probs_reference.npy', probs[M.REFERENCE])
    rel = M.reliability_table((y == 1).astype(float), probs[M.REFERENCE][:, 1])
    rel.to_csv(OUT / 'R1_reliability_draw_reference.csv', index=False, encoding='utf-8-sig')
    print('reference reliability (10 equal-frequency bins):\n' + rel.round(4).to_string(index=False))
    return train, test, base, probs


def uncertainty(test, p, base):
    """Match-week cluster bootstrap for the reference model and the paired comparison with closing odds."""
    y, wk, pred = test['y'].to_numpy(), test['week'].to_numpy(), p.argmax(1)
    rows = []
    stats = {
        'accuracy': lambda i: (pred[i] == y[i]).mean(),
        'draw_recall': lambda i: recall(pred[i], y[i]),
        'mean_P_draw_minus_observed_pp': lambda i: 100 * (p[i, 1].mean() - (y[i] == 1).mean()),
        'auc_draw': lambda i: roc_auc_score(y[i] == 1, p[i, 1]),
    }
    idx = np.arange(len(y))
    for k, f in stats.items():
        lo, hi = M.cluster_bootstrap(f, wk)
        rows.append({'quantity': f'reference {k}', 'estimate': f(idx), 'ci_lo': lo, 'ci_hi': hi})

    po = M.odds_probs(test, 'close')
    ok = ~np.isnan(po).any(axis=1)
    yo, a, b = y[ok], pred[ok] == y[ok], po[ok].argmax(1) == y[ok]
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    ll_m = -np.log(np.clip(p[ok][np.arange(ok.sum()), yo], 1e-12, 1))
    ll_o = -np.log(po[ok][np.arange(ok.sum()), yo])
    j = np.arange(ok.sum())
    for k, f in {'accuracy difference (model - closing odds), pp': lambda i: 100 * (a[i].mean() - b[i].mean()),
                 'log-loss difference (model - closing odds)': lambda i: ll_m[i].mean() - ll_o[i].mean()}.items():
        lo, hi = M.cluster_bootstrap(f, wk[ok])
        rows.append({'quantity': k, 'estimate': f(j), 'ci_lo': lo, 'ci_hi': hi})
    p_mcn = binomtest(n10, n10 + n01, 0.5).pvalue
    rows.append({'quantity': f'McNemar exact p (model-only correct {n10}, odds-only correct {n01})', 'estimate': p_mcn})
    save(rows, 'R1_uncertainty_reference.csv')
    class_brier = pd.DataFrame([
        {'outcome': lab, 'n': int(len(y)), 'brier_score': float(np.mean((p[:, k] - (y == k)) ** 2))}
        for k, lab in enumerate('HDA')])
    class_brier.to_csv(OUT / 'R1_classwise_brier.csv', index=False, encoding='utf-8-sig')
    for r in rows:
        ci = f' [{r["ci_lo"]:.4f}, {r["ci_hi"]:.4f}]' if 'ci_lo' in r else ''
        print(f'  {r["quantity"]:62s} {r["estimate"]:.4f}{ci}')
    print(f'  (n paired = {ok.sum()}; CIs: 95% percentile, {len(np.unique(wk))} ISO match weeks resampled)')


def rolling_origin(df, sets, main_ref):
    rows = []
    for s in ROLLING_SEASONS:
        tr, te = M.season_split(df, s)
        p, _, _ = M.fit_predict(M.REFERENCE, tr, te, sets['all'])
        if s == '2025-26':
            same = np.array_equal(p, main_ref)
            print(f'  2025-26 fold identical to main analysis: {same}')
            assert same
        m = M.evaluate(te['y'].to_numpy(), p, M.train_base_rate(tr))
        line(f'{s} (n_train {len(tr)})', m)
        rows.append({'test_season': s, 'n_train': len(tr), **M.flat(m)})
    save(rows, 'R1_rolling_origin.csv')


def odds_ablation(sets, train, test, base):
    rows = []
    for k, cols in sets.items():
        p, _, keep = M.fit_predict(M.REFERENCE, train, test, cols)
        m = M.evaluate(test['y'].to_numpy(), p, base)
        line(f'{k} (k={len(keep)})', m)
        rows.append({'feature_set': k, 'n_features': len(keep), **M.flat(m)})
    save(rows, 'R1_odds_ablation.csv')


def decision_rules(df, sets, train, test, base, p_ref):
    vtr, val = M.season_split(df, '2024-25')
    yv = val['y'].to_numpy()
    pv, _, _ = M.fit_predict(M.REFERENCE, vtr, val, sets['all'])
    acc0 = (pv.argmax(1) == yv).mean()
    grid = pd.DataFrame([{'tau': t, 'val_accuracy': (M.threshold_rule(pv, t) == yv).mean(),
                          'val_draw_recall': recall(M.threshold_rule(pv, t), yv),
                          'val_n_pred_draw': int((M.threshold_rule(pv, t) == 1).sum())} for t in TAU_GRID])
    grid.to_csv(OUT / 'R1_val_threshold_grid.csv', index=False, encoding='utf-8-sig')
    feasible = grid[grid['val_accuracy'] >= acc0 - MAX_ACC_DROP]
    tau = float(feasible.sort_values(['val_draw_recall', 'tau'], ascending=[False, False]).iloc[0]['tau'])
    g = grid.set_index('tau').loc[tau]
    print(f'  validation 2024-25 (train {len(vtr)}): argmax acc {100 * acc0:.2f}%, recall {100 * recall(pv.argmax(1), yv):.2f}%')
    print(f'  objective: max draw recall s.t. accuracy >= argmax - {100 * MAX_ACC_DROP:.0f} pp -> tau* = {tau} '
          f'(val acc {100 * g["val_accuracy"]:.2f}%, recall {100 * g["val_draw_recall"]:.2f}%)')
    pvb, _, _ = M.fit_predict(M.REFERENCE, vtr, val, sets['all'], balanced=True)
    print(f'  class-weighted on validation: acc {100 * (pvb.argmax(1) == yv).mean():.2f}%, recall {100 * recall(pvb.argmax(1), yv):.2f}%')

    y = test['y'].to_numpy()
    pb, _, _ = M.fit_predict(M.REFERENCE, train, test, sets['all'], balanced=True)
    rows = []
    for label, p, pred in (('argmax', p_ref, None), (f'threshold tau*={tau}', p_ref, M.threshold_rule(p_ref, tau)),
                           ('class-weighted argmax', pb, None)):
        m = M.evaluate(y, p, base, pred)
        line(label, m)
        rows.append({'rule': label, **M.flat(m)})
    save(rows, 'R1_decision_rules.csv')
    surface = pd.DataFrame([{'tau': t, 'accuracy': (M.threshold_rule(p_ref, t) == y).mean(),
                             'draw_recall': recall(M.threshold_rule(p_ref, t), y),
                             'draw_precision': ((M.threshold_rule(p_ref, t) == 1) & (y == 1)).sum()
                             / max((M.threshold_rule(p_ref, t) == 1).sum(), 1),
                             'n_pred_draw': int((M.threshold_rule(p_ref, t) == 1).sum())} for t in TAU_GRID])
    surface.to_csv(OUT / 'R1_test_threshold_surface.csv', index=False, encoding='utf-8-sig')
    return tau


def hpms(test, p, base):
    y, pred = test['y'].to_numpy(), p.argmax(1)
    missed = (y == 1) & (pred != 1)
    rows = []
    for thr in (0.20, 0.25, 0.30, base):
        k, n = int((p[missed, 1] >= thr).sum()), int(missed.sum())
        lo, hi = M.wilson(k, n)
        rows.append({'threshold': thr, 'k': k, 'n_missed_draws': n, 'HPMS': k / n, 'ci_lo': lo, 'ci_hi': hi,
                     'constant_0.26_predictor_HPMS': float(0.26 >= thr)})
        print(f'  threshold {thr:.4f}: {k}/{n} = {100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]')
    save(rows, 'R1_hpms_threshold_sensitivity.csv')
    for lab, mask in (('draws', y == 1), ('non-draws', y != 1)):
        q = np.quantile(p[mask, 1], [0.25, 0.5, 0.75])
        print(f'  P(draw) among {lab}: median {q[1]:.3f} (IQR {q[0]:.3f}-{q[2]:.3f})')


def random_baselines(train, test):
    y = test['y'].to_numpy()
    freq = np.bincount(train['y'], minlength=3) / len(train)
    rng = np.random.default_rng(M.SEED)
    rows = []
    for label, pr in (('uniform', np.full(3, 1 / 3)), ('training class proportions', freq)):
        sims = []
        for _ in range(N_SIM):
            pred = rng.choice(3, size=len(y), p=pr)
            npd = (pred == 1).sum()
            sims.append(((pred == y).mean(), recall(pred, y), ((pred == 1) & (y == 1)).sum() / max(npd, 1)))
        s = np.array(sims)
        rows.append({'baseline': label, 'class_probs': np.round(pr, 4).tolist(),
                     'accuracy_mean': s[:, 0].mean(), 'accuracy_sd': s[:, 0].std(),
                     'recall_mean': s[:, 1].mean(), 'recall_sd': s[:, 1].std(), 'precision_mean': s[:, 2].mean()})
        print(f'  {label:28s} acc {100 * s[:, 0].mean():.2f}±{100 * s[:, 0].std():.2f} | recall '
              f'{100 * s[:, 1].mean():.2f}±{100 * s[:, 1].std():.2f} | precision {100 * s[:, 2].mean():.2f}')
    save(rows, 'R1_random_baselines.csv')


def subsets(train, test, p):
    def gap(d):
        return (d['Imp_close_H'] - d['Imp_close_A']).abs()

    def rest(d):
        return d[['HomeRest', 'AwayRest']].min(axis=1)

    groups = {
        'balanced (closing-odds gap < 0.15)': lambda d: gap(d) < 0.15,
        'moderate (0.15-0.35)': lambda d: (gap(d) >= 0.15) & (gap(d) <= 0.35),
        'lopsided (> 0.35)': lambda d: gap(d) > 0.35,
        'congested (min rest <= 5 days)': lambda d: rest(d) <= 5,
        'normal (6-8 days)': lambda d: (rest(d) >= 6) & (rest(d) <= 8),
        'extended (>= 9 days)': lambda d: rest(d) >= 9,
    }
    y, wk, pred = test['y'].to_numpy(), test['week'].to_numpy(), p.argmax(1)
    masks, rows = {}, []
    for label, f in groups.items():
        mt = f(test).to_numpy()
        masks[label] = mt
        sb = M.train_base_rate(train[f(train)])
        m = M.evaluate(y[mt], p[mt], sb)
        line(label, m)
        rows.append({'subset': label, 'train_draw_rate': sb, **M.flat(m)})
    save(rows, 'R1_subsets.csv')
    a, b = masks['balanced (closing-odds gap < 0.15)'], masks['lopsided (> 0.35)']
    f = lambda i: recall(pred[i][a[i]], y[i][a[i]]) - recall(pred[i][b[i]], y[i][b[i]])
    lo, hi = M.cluster_bootstrap(f, wk)
    print(f'  recall balanced - lopsided: {100 * f(np.arange(len(y))):.2f} pp [{100 * lo:.2f}, {100 * hi:.2f}] (week-cluster bootstrap)')


def cross_league(sets, train, test, p_global):
    y = test['y'].to_numpy()
    rows = []
    for div, name in LEAGUES.items():
        mt = (test['Div'] == div).to_numpy()
        tr_l = train[train['Div'] == div]
        base_l = M.train_base_rate(tr_l)
        p_l, _, _ = M.fit_predict(M.REFERENCE, tr_l, test[mt], sets['all'])
        for kind, p in (('global model', p_global[mt]), ('league model', p_l)):
            m = M.evaluate(y[mt], p, base_l)
            line(f'{name} {kind}', m)
            rows.append({'league': name, 'model': kind, 'train_draw_rate': base_l, **M.flat(m)})
    save(rows, 'R1_cross_league.csv')


def middle_class(test, p_ref):
    """Where do draws sit on the home-minus-away probability axis, relative to home and away wins?"""
    y = test['y'].to_numpy()
    po = M.odds_probs(test, 'close')
    rows = []
    for src, p in (('reference model', p_ref), ('closing odds', po)):
        d = p[:, 0] - p[:, 2]
        for k, lab in enumerate('HDA'):
            v = d[(y == k) & ~np.isnan(d)]
            q = np.quantile(v, [0.25, 0.5, 0.75])
            rows.append({'source': src, 'outcome': lab, 'n': len(v), 'mean_PH_minus_PA': v.mean(),
                         'q25': q[0], 'median': q[1], 'q75': q[2],
                         'mean_P_draw': np.nanmean(p[(y == k), 1])})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / 'R1_middle_class.csv', index=False, encoding='utf-8-sig')
    print(t.round(4).to_string(index=False))


def external_check(df, sets, tau):
    tr, ext = M.season_split(df, '2026-27')
    base = M.train_base_rate(tr)
    y = ext['y'].to_numpy()
    print(f'  train {len(tr)} (to {tr["Date"].max().date()}), external {len(ext)} '
          f'({ext["Date"].min().date()} to {ext["Date"].max().date()}), train draw rate {base:.4f}')
    print(f'  Elo source: {ext["elo_source"].value_counts().to_dict()}')
    rows = []
    for name in M.MODELS:
        p, _, _ = M.fit_predict(name, tr, ext, sets['all'])
        m = M.evaluate(y, p, base)
        line(name, m)
        rows.append({'model': name, 'rule': 'argmax', **M.flat(m)})
        if name == M.REFERENCE:
            m = M.evaluate(y, p, base, M.threshold_rule(p, tau))
            line(f'  threshold tau*={tau}', m)
            rows.append({'model': name, 'rule': f'threshold tau*={tau}', **M.flat(m)})
    pb, _, _ = M.fit_predict(M.REFERENCE, tr, ext, sets['all'], balanced=True)
    m = M.evaluate(y, pb, base)
    line('  class-weighted', m)
    rows.append({'model': M.REFERENCE, 'rule': 'class-weighted argmax', **M.flat(m)})
    m, _, _ = odds_eval(ext, base, 'close')
    line('Bookmaker favourite (close)', m)
    rows.append({'model': 'Bookmaker favourite (close)', 'rule': 'argmax', **M.flat(m)})
    save(rows, 'R1_external_2026_27.csv')


def main():
    df, families = M.load()
    sets = M.feature_sets(families)
    section('[0] Software, seed, model settings')
    write_settings()
    section('[1] Data audit')
    data_audit(df, sets)
    section('[2] Main analysis: five models + bookmaker favourite, 2025-26 test season')
    train, test, base, probs = main_analysis(df, sets)
    p_ref = probs[M.REFERENCE]
    section('[3] Uncertainty: match-week cluster bootstrap; paired comparison with closing odds')
    uncertainty(test, p_ref, base)
    section('[4] Rolling origin (reference model)')
    rolling_origin(df, sets, p_ref)
    section('[5] Odds ablation (reference model)')
    odds_ablation(sets, train, test, base)
    section('[6] Decision rules (chosen on 2024-25 validation, applied once to 2025-26)')
    tau = decision_rules(df, sets, train, test, base, p_ref)
    section('[7] HPMS threshold sensitivity (exploratory)')
    hpms(test, p_ref, base)
    section('[8] Random baselines')
    random_baselines(train, test)
    section('[9] Subsets (reference model; HPMS/BSS use subset training draw rate)')
    subsets(train, test, p_ref)
    section('[10] Cross-league')
    cross_league(sets, train, test, p_ref)
    section('[11] Position of draws on the P(H) - P(A) axis')
    middle_class(test, p_ref)
    section('[12] External check: 2026-27 matches played so far (evaluated once)')
    external_check(df, sets, tau)


if __name__ == '__main__':
    main()
