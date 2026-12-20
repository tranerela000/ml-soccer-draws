"""
Step 2 of the R1 pipeline: shared modeling and evaluation used by every analysis.

Every analysis gets its probabilities from `fit_predict`, so the same (train rows, test rows,
features, model) always gives identical output; the 2025-26 rolling-origin fold is the main analysis.
Preprocessing parameters (feature screening, medians, scaling) are estimated on training rows only.
Hyperparameters were selected by expanding-window validation on 2021-22 to 2024-25 (R1_tune.py).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / 'data'
RESULTS = HERE / 'results'
SEED = 42
LABELS = {'H': 0, 'D': 1, 'A': 2}
MODELS = ['Logistic regression', 'Random forest', 'LightGBM', 'MLP', 'XGBoost (reference)']
REFERENCE = 'XGBoost (reference)'


def load():
    df = pd.read_csv(DATA / 'R1_matches.csv', low_memory=False, encoding='utf-8-sig')
    df['Date'] = pd.to_datetime(df['Date'])
    df['y'] = df['FTR'].map(LABELS)
    df['week'] = df['Date'].dt.strftime('%G-%V')
    families = json.loads((DATA / 'R1_feature_families.json').read_text(encoding='utf-8'))
    return df, families


def is_closing(col):
    return col.startswith(('B365C', 'BWC', 'MaxC', 'AvgC')) or col == 'AHCh' or col.endswith('_close') or '_close_' in col


def feature_sets(families):
    odds = families['bookmaker odds']
    other = [c for fam, cols in families.items() if fam != 'bookmaker odds' for c in cols]
    return {
        'all': odds + other,
        'odds_only': odds,
        'no_odds': other,
        'pre_closing_odds_only': [c for c in odds if not is_closing(c)],
        'closing_odds_only': [c for c in odds if is_closing(c)],
    }


def season_split(df, test_season, first_season='2020-21'):
    """Training = all league seasons from first_season up to (not including) test_season."""
    d = df[df['period'] != 'warmup']
    return d[(d['Season'] >= first_season) & (d['Season'] < test_season)], d[d['Season'] == test_season]


def preprocess(train, test, features, max_missing=0.5):
    keep = [c for c in features if train[c].isna().mean() <= max_missing]
    med = train[keep].median()
    return train[keep].fillna(med).to_numpy(float), test[keep].fillna(med).to_numpy(float), keep


def make_model(name):
    if name == 'Logistic regression':
        return Pipeline([('scale', StandardScaler()),
                         ('clf', LogisticRegression(C=0.01, max_iter=5000, random_state=SEED))])
    if name == 'Random forest':
        return RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=50,
                                      n_jobs=-1, random_state=SEED)
    if name == 'LightGBM':
        return LGBMClassifier(n_estimators=100, max_depth=3, num_leaves=7, learning_rate=0.05,
                              subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0,
                              min_child_samples=20, verbose=-1, random_state=SEED)
    if name == 'MLP':
        return Pipeline([('scale', StandardScaler()),
                         ('clf', MLPClassifier(hidden_layer_sizes=(32, 16), alpha=0.5, early_stopping=True,
                                               max_iter=500, random_state=SEED))])
    if name == REFERENCE:
        return XGBClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, subsample=0.7,
                             colsample_bytree=0.5, reg_alpha=1.0, reg_lambda=5.0, min_child_weight=20,
                             objective='multi:softprob', tree_method='hist', eval_metric='mlogloss',
                             random_state=SEED, n_jobs=1)
    raise ValueError(name)


def fit_predict(name, train, test, features, balanced=False):
    """Return (test probabilities [n, 3] in H/D/A order, train probabilities, kept features)."""
    Xtr, Xte, keep = preprocess(train, test, features)
    y = train['y'].to_numpy()
    model = make_model(name)
    kw = {}
    if balanced:
        freq = np.bincount(y, minlength=3) / len(y)
        w = 1.0 / (3 * freq[y])
        kw = {'clf__sample_weight': w} if isinstance(model, Pipeline) else {'sample_weight': w}
    model.fit(Xtr, y, **kw)
    return model.predict_proba(Xte), model.predict_proba(Xtr), keep


def odds_probs(df, kind='close'):
    """Bookmaker probabilities: inverse of the market-average odds, normalised proportionally to remove the overround."""
    return df[[f'Imp_{kind}_{k}' for k in 'HDA']].to_numpy(float)


def threshold_rule(p, tau):
    """Predict a draw when P(draw) >= tau, otherwise the more likely of home/away win."""
    return np.where(p[:, 1] >= tau, 1, np.where(p[:, 0] >= p[:, 2], 0, 2))


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def _newton(X, y, offset, iters=100):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-(X @ b + offset)))
        step = np.linalg.solve(X.T @ (X * (mu * (1 - mu))[:, None]), X.T @ (y - mu))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return b


def calibration_slope_intercept(y_draw, p_draw):
    """Slope from logit(y) ~ a + b*logit(p); intercept is calibration-in-the-large (slope fixed at 1)."""
    p = np.clip(p_draw, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    slope = _newton(np.column_stack([np.ones_like(lp), lp]), y_draw, 0.0)[1]
    intercept = _newton(np.ones((len(lp), 1)), y_draw, lp)[0]
    return slope, intercept


def ece_draw(y_draw, p_draw, bins=10):
    edges = np.quantile(p_draw, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p_draw, side='right') - 1, 0, bins - 1)
    return sum((idx == b).mean() * abs(p_draw[idx == b].mean() - y_draw[idx == b].mean())
               for b in range(bins) if (idx == b).any())


def reliability_table(y_draw, p_draw, bins=10):
    order = np.argsort(p_draw, kind='stable')
    rows = []
    for b, part in enumerate(np.array_split(order, bins)):
        k, n = int(y_draw[part].sum()), len(part)
        lo, hi = wilson(k, n)
        rows.append({'bin': b, 'n': n, 'mean_pred': p_draw[part].mean(), 'obs_rate': k / n, 'ci_lo': lo, 'ci_hi': hi})
    return pd.DataFrame(rows)


def evaluate(y, p, base_rate, pred=None):
    """Metrics for one set of predictions. base_rate = training-period draw rate."""
    y = np.asarray(y)
    pred = p.argmax(axis=1) if pred is None else np.asarray(pred)
    yd, pd_ = (y == 1).astype(float), p[:, 1]
    n, n_draw, n_pred = len(y), int(yd.sum()), int((pred == 1).sum())
    tp = int(((pred == 1) & (y == 1)).sum())
    correct = int((pred == y).sum())
    slope, intercept = calibration_slope_intercept(yd, pd_)
    brier_draw = np.mean((pd_ - yd) ** 2)
    missed = (y == 1) & (pred != 1)
    onehot = np.eye(3)[y]
    return {
        'n': n, 'accuracy': correct / n, 'accuracy_ci': wilson(correct, n),
        'n_draws': n_draw, 'n_pred_draw': n_pred, 'draw_tp': tp,
        'draw_recall': tp / n_draw if n_draw else np.nan, 'recall_ci': wilson(tp, n_draw),
        'draw_precision': tp / n_pred if n_pred else np.nan, 'precision_ci': wilson(tp, n_pred),
        'mean_pred_draw': pd_.mean(), 'observed_draw': yd.mean(),
        'observed_ci': wilson(n_draw, n), 'gap_pp': 100 * (pd_.mean() - yd.mean()),
        'ECE_pp': 100 * ece_draw(yd, pd_), 'calib_slope': slope, 'calib_intercept': intercept,
        'brier_draw': brier_draw,
        'BSS_draw_vs_base': 1 - brier_draw / np.mean((base_rate - yd) ** 2),
        'brier_multiclass': np.mean(np.sum((p - onehot) ** 2, axis=1)) / 3,
        'log_loss': log_loss(y, np.clip(p, 1e-12, 1), labels=[0, 1, 2]),
        'auc_draw': roc_auc_score(yd, pd_) if 0 < n_draw < n else np.nan,
        'HPMS': (pd_[missed] >= base_rate).mean() if missed.any() else np.nan,
        'HPMS_threshold': base_rate,
    }


def flat(metrics):
    """Expand (lo, hi) tuples into *_lo / *_hi columns for CSV output."""
    out = {}
    for k, v in metrics.items():
        if isinstance(v, tuple):
            out[f'{k}_lo'], out[f'{k}_hi'] = v
        else:
            out[k] = v
    return out


def cluster_bootstrap(stat, clusters, n_boot=2000, seed=SEED, alpha=0.05):
    """Percentile CI for stat(index_array), resampling whole clusters (match weeks) with replacement."""
    clusters = np.asarray(clusters)
    groups = [np.flatnonzero(clusters == c) for c in np.unique(clusters)]
    rng = np.random.default_rng(seed)
    vals = [stat(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
            for _ in range(n_boot)]
    return tuple(np.quantile(vals, [alpha / 2, 1 - alpha / 2]))


def train_base_rate(train):
    return (train['y'] == 1).mean()


if __name__ == '__main__':
    df, families = load()
    sets = feature_sets(families)
    print({k: len(v) for k, v in sets.items()})
    train, test = season_split(df, '2025-26')
    base = train_base_rate(train)
    print(f'train {len(train)} ({train["Date"].min().date()} to {train["Date"].max().date()}), '
          f'test {len(test)}, train draw rate {base:.4f}')
    for name in MODELS:
        p, ptr, keep = fit_predict(name, train, test, sets['all'])
        m = evaluate(test['y'], p, base)
        print(f'{name:22s} k={len(keep)} train acc {(ptr.argmax(1) == train["y"]).mean():.4f} | '
              f'acc {m["accuracy"]:.4f} | draws {m["draw_tp"]}/{m["n_draws"]} (pred {m["n_pred_draw"]}) | '
              f'P(D) {m["mean_pred_draw"]:.4f} vs {m["observed_draw"]:.4f} | slope {m["calib_slope"]:.2f} | '
              f'logloss {m["log_loss"]:.4f} | AUC_D {m["auc_draw"]:.3f}')
    for kind in ('close', 'pre'):
        p = odds_probs(test, kind)
        ok = ~np.isnan(p).any(axis=1)
        m = evaluate(test['y'][ok], p[ok], base)
        print(f'odds favourite ({kind:5s}) n={m["n"]} acc {m["accuracy"]:.4f} | draws {m["draw_tp"]}/{m["n_draws"]} '
              f'(pred {m["n_pred_draw"]}) | logloss {m["log_loss"]:.4f} | AUC_D {m["auc_draw"]:.3f}')