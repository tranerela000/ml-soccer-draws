"""Create the six R1 figures and their source tables from frozen analysis outputs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from PIL import Image

import R1_model as M

OUT = M.RESULTS
FIG = OUT / 'figures'
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10,
    'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.08,
})
BLUE, ORANGE, GREEN, RED, GREY = '#0072B2', '#E69F00', '#009E73', '#D55E00', '#6C757D'
MODEL_LABELS = ['Logistic\nregression', 'Random\nforest', 'LightGBM', 'MLP', 'XGBoost\n(reference)']
AI_NOTE = ('Figure produced by Python code written with assistance from Claude (Anthropic); '
           'plotted values are read directly from the analysis output files.')
CAPTIONS = {}


def style(ax):
    ax.grid(axis='y', color='#DDDDDD', linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def save(fig, stem, caption):
    fig.savefig(FIG / f'{stem}.pdf')
    fig.savefig(FIG / f'{stem}.png', dpi=300)
    path = FIG / f'{stem}.png'
    with Image.open(path) as image:
        image.convert('RGB').save(FIG / f'{stem}.tif', format='TIFF', compression='tiff_lzw', dpi=(300, 300))
    CAPTIONS[stem] = caption + ' ' + AI_NOTE
    plt.close(fig)
    print(stem, 'saved', flush=True)


def confusion_source():
    path = OUT / 'R1_confusion_matrices.csv'
    if not path.exists():
        df, families = M.load()
        features = M.feature_sets(families)['all']
        train, test = M.season_split(df, '2025-26')
        rows = []
        for name in M.MODELS:
            p, _, _ = M.fit_predict(name, train, test, features)
            cm = pd.crosstab(pd.Series(test['y'].to_numpy(), name='actual'),
                             pd.Series(p.argmax(axis=1), name='predicted')).reindex(
                                 index=range(3), columns=range(3), fill_value=0)
            np.testing.assert_array_equal(cm.sum(axis=1).to_numpy(), [771, 446, 535])
            for actual in range(3):
                for predicted in range(3):
                    rows.append({'model': name, 'actual': 'HDA'[actual], 'predicted': 'HDA'[predicted],
                                 'count': int(cm.loc[actual, predicted]),
                                 'row_percent': 100 * cm.loc[actual, predicted] / cm.loc[actual].sum()})
        pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')
    return pd.read_csv(path)


def fig_confusion(cm):
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.45), sharey=True)
    for ax, name, label in zip(axes, M.MODELS, MODEL_LABELS):
        matrix = cm[cm['model'] == name].pivot(index='actual', columns='predicted', values='count').loc[list('HDA'), list('HDA')]
        counts = matrix.to_numpy()
        row_pct = 100 * counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(row_pct, cmap='Blues', vmin=0, vmax=100)
        for i in range(3):
            for j in range(3):
                color = 'white' if row_pct[i, j] > 50 else '#111111'
                ax.text(j, i, f'{counts[i, j]}\n({row_pct[i, j]:.1f}%)', ha='center', va='center',
                        fontsize=7, color=color)
        ax.set_title(label, pad=5)
        ax.set_xticks(range(3), list('HDA'))
        ax.set_yticks(range(3), list('HDA') if ax is axes[0] else [])
        ax.set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    fig.suptitle('Argmax confusion matrices, 2025–26 (n = 1,752)', y=1.02, fontsize=10)
    fig.tight_layout()
    save(fig, 'Fig1_confusion_matrices',
         'Fig 1. Confusion matrices for the five classifiers under argmax. Cells show counts and row percentages. '
         'H, D, and A denote home win, draw, and away win. Draws were the actual outcome in 446 matches, '
         'yet models predicted draws only 41–216 times. Source: R1_confusion_matrices.csv.')


def fig_reliability(rel):
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    x, y = rel['mean_pred'].to_numpy(), rel['obs_rate'].to_numpy()
    lo, hi = rel['ci_lo'].to_numpy(), rel['ci_hi'].to_numpy()
    ax.fill_between(x, lo, hi, color=BLUE, alpha=0.16, label='95% Wilson CI')
    ax.plot(x, y, 'o-', color=BLUE, label='Equal-frequency bins')
    ax.plot([0.1, 0.4], [0.1, 0.4], '--', color=GREY, label='Perfect calibration')
    for xi, yi in zip(x, y):
        ax.annotate(f'{yi:.2f}', (xi, yi), xytext=(0, 5), textcoords='offset points', ha='center', fontsize=7)
    ax.set(xlim=(0.12, 0.37), ylim=(0.08, 0.46), xlabel='Mean predicted P(draw)',
           ylabel='Observed draw rate', title='XGBoost draw reliability, 2025–26')
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, loc='upper left')
    style(ax)
    fig.tight_layout()
    save(fig, 'Fig2_draw_reliability',
         'Fig 2. Draw reliability for the XGBoost reference in 1,752 matches from 2025–26. '
         'Ten equal-frequency bins (about 175 matches each) are shown with 95% Wilson intervals. '
         'The calibration-in-the-large is close to the observed rate, but this aggregate agreement does not establish '
         'conditional calibration or strong discrimination (draw AUC = 0.579). Source: R1_reliability_draw_reference.csv.')


def fig_surface(surface, rules):
    arg = rules.set_index('rule').loc['argmax']
    threshold = rules.set_index('rule').loc['threshold tau*=0.315']
    weighted = rules.set_index('rule').loc['class-weighted argmax']
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
    ax = axes[0]
    ax.plot(100 * surface['draw_recall'], 100 * surface['accuracy'], '-', color=GREY, label='Threshold sweep')
    ax.axhline(100 * (arg['accuracy'] - 0.02), color=RED, linestyle='--', linewidth=1,
               label='Argmax accuracy − 2 pp')
    points = [(arg, 'Argmax', BLUE), (threshold, r'$\tau^*=0.315$', GREEN), (weighted, 'Class-weighted', ORANGE)]
    for row, label, color in points:
        ax.scatter(100 * row['draw_recall'], 100 * row['accuracy'], s=42, color=color, zorder=5)
        ax.annotate(label, (100 * row['draw_recall'], 100 * row['accuracy']),
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    ax.set(xlabel='Draw recall (%)', ylabel='Overall accuracy (%)', title='Recall–accuracy trade-off',
           xlim=(0, 97), ylim=(33, 57))
    ax.legend(frameon=False, loc='upper right')
    style(ax)
    ax = axes[1]
    ax.plot(100 * surface['draw_recall'], 100 * surface['draw_precision'], '-', color=GREY, label='Threshold sweep')
    for row, label, color in points:
        ax.scatter(100 * row['draw_recall'], 100 * row['draw_precision'], s=42, color=color, zorder=5)
        ax.annotate(label, (100 * row['draw_recall'], 100 * row['draw_precision']),
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    ax.set(xlabel='Draw recall (%)', ylabel='Draw precision (%)', title='Recall–precision trade-off',
           xlim=(0, 97), ylim=(20, 44))
    ax.legend(frameon=False, loc='lower right')
    style(ax)
    fig.tight_layout()
    save(fig, 'Fig4_decision_operating_surface',
         'Fig 4. Decision-rule operating surface for XGBoost probabilities on 2025–26. The grey curve varies the draw '
         'threshold from 0.20 to 0.40; argmax, the validation-selected threshold (0.315), and class-weighted argmax are '
         'marked. Increasing draw recall reduces accuracy and, beyond the selected threshold, precision. '
         'The threshold was selected on 2024–25 to maximise recall subject to an accuracy loss of at most 2 percentage '
         'points. Sources: R1_test_threshold_surface.csv and R1_decision_rules.csv.')


def fig_distribution(df, probs):
    test = df[df['Season'] == '2025-26']
    y = test['y'].to_numpy()
    np.testing.assert_array_equal(np.bincount(y, minlength=3), [771, 446, 535])
    draw, other = probs[:, 1][y == 1], probs[:, 1][y != 1]
    bins = np.linspace(0.08, 0.46, 31)
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.hist(other, bins=bins, density=True, histtype='stepfilled', alpha=0.30, color=GREY, label=f'Not a draw (n={len(other)})')
    ax.hist(other, bins=bins, density=True, histtype='step', color=GREY, linewidth=1.4)
    ax.hist(draw, bins=bins, density=True, histtype='stepfilled', alpha=0.30, color=ORANGE, label=f'Draw (n={len(draw)})')
    ax.hist(draw, bins=bins, density=True, histtype='step', color=ORANGE, linewidth=1.6)
    ax.axvline(M.train_base_rate(M.season_split(df, '2025-26')[0]), color=BLUE, linestyle='--', linewidth=1.2,
               label='Training draw rate (0.254)')
    ax.set(xlabel='Predicted P(draw)', ylabel='Density', title='Draw-probability distributions, 2025–26')
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    save(fig, 'Fig3_draw_probability_distribution',
         'Fig 3. Distribution of XGBoost draw probabilities by observed outcome in 2025–26. Medians were 0.282 for '
         'draws and 0.268 for other outcomes; the distributions overlap substantially. The dashed line is the training '
         'draw rate, not a decision threshold. Sources: R1_test_probs_reference.npy and R1_matches.csv.')


def fig_rolling(rolling):
    seasons = rolling['test_season'].tolist()
    x = np.arange(len(seasons))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), sharex=True)
    ax = axes[0]
    y = 100 * rolling['draw_recall'].to_numpy()
    ax.errorbar(x, y, yerr=[y - 100 * rolling['recall_ci_lo'], 100 * rolling['recall_ci_hi'] - y],
                fmt='o-', color=BLUE, capsize=3, linewidth=1.4)
    for xi, yi, tp, n in zip(x, y, rolling['draw_tp'], rolling['n_draws']):
        ax.annotate(f'{tp}/{n}', (xi, yi), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=7)
    ax.set(ylabel='Draw recall (%)', title='Argmax draw recall', ylim=(0, 8))
    ax.set_xticks(x, seasons)
    style(ax)
    ax = axes[1]
    gap = rolling['gap_pp'].to_numpy()
    ax.bar(x, gap, color=[BLUE if value >= 0 else ORANGE for value in gap], width=0.6)
    ax.axhline(0, color='black', linewidth=0.8)
    for xi, value in zip(x, gap):
        ax.annotate(f'{value:+.1f}', (xi, value), xytext=(0, 4 if value >= 0 else -11),
                    textcoords='offset points', ha='center', fontsize=7)
    ax.set(ylabel='Mean P(draw) − observed draw rate (pp)', title='Calibration-in-the-large gap')
    ax.set_xticks(x, seasons)
    style(ax)
    fig.tight_layout()
    save(fig, 'Fig5_rolling_origin',
         'Fig 5. Expanding-window XGBoost results by validation season. Left: argmax draw recall with 95% Wilson '
         'intervals and hit counts. Right: mean predicted minus observed draw rate in percentage points. '
         'The final fold is identical to the main 2025–26 analysis; earlier folds use only seasons available at the time. '
         'The figure is descriptive and does not establish a monotonic temporal trend. Source: R1_rolling_origin.csv.')


def fig_external(rules, external):
    order = ['argmax', 'threshold tau*=0.315', 'class-weighted argmax']
    a = rules.set_index('rule').loc[order]
    b = external[external['model'] == M.REFERENCE].set_index('rule').loc[order]
    data = [a, b]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharex=True)
    for ax, metric, title, ylim in [(axes[0], 'accuracy', 'Overall accuracy', (0.43, 0.59)),
                                    (axes[1], 'draw_recall', 'Draw recall', (-0.01, 0.44))]:
        width = 0.34
        for k, (frame, label, color) in enumerate(zip(data, ['2025–26', '2026–27'], [BLUE, ORANGE])):
            values = frame[metric].to_numpy()
            positions = np.arange(3) + (k - 0.5) * width
            bars = ax.bar(positions, values, width=width, color=color, label=label)
            for bar, value in zip(bars, values):
                ax.annotate(f'{100 * value:.1f}%', (bar.get_x() + bar.get_width() / 2, value),
                            xytext=(0, 3), textcoords='offset points', ha='center', fontsize=7)
            if metric == 'accuracy':
                low, high = frame['accuracy_ci_lo'].to_numpy(), frame['accuracy_ci_hi'].to_numpy()
            else:
                low, high = frame['recall_ci_lo'].to_numpy(), frame['recall_ci_hi'].to_numpy()
            ax.errorbar(positions, values, yerr=[values - low, high - values], fmt='none',
                        ecolor='#222222', capsize=2, linewidth=0.8)
        ax.set_xticks(range(3), ['Argmax', 'Threshold', 'Class-weighted'])
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(title)
        ax.legend(frameon=False)
        style(ax)
    fig.tight_layout()
    save(fig, 'Fig6_external_rule_comparison',
         'Fig 6. Frozen XGBoost decision rules in the development-informed 2025–26 season and the external 2026–27 '
         'check. Bars show overall accuracy and draw recall; error bars show 95% Wilson intervals. '
         'Threshold recall decreased from 21.30% (95% CI 17.75–25.34) to 9.52% (5.53–15.91), whereas class-weighted '
         'argmax yielded 37.44% (33.08–42.02) and 31.75% (24.26–40.31) with lower accuracy and upward-biased mean '
         'draw probabilities. Sources: R1_decision_rules.csv and R1_external_2026_27.csv.')


def main():
    cm = confusion_source()
    main_df = pd.read_csv(OUT / 'R1_main.csv')
    assert set(M.MODELS).issubset(set(main_df['model']))
    fig_confusion(cm)
    fig_reliability(pd.read_csv(OUT / 'R1_reliability_draw_reference.csv'))
    rules = pd.read_csv(OUT / 'R1_decision_rules.csv')
    df, _ = M.load()
    fig_distribution(df, np.load(OUT / 'R1_test_probs_reference.npy'))
    fig_surface(pd.read_csv(OUT / 'R1_test_threshold_surface.csv'), rules)
    fig_rolling(pd.read_csv(OUT / 'R1_rolling_origin.csv'))
    fig_external(rules, pd.read_csv(OUT / 'R1_external_2026_27.csv'))
    (FIG / 'figure_captions.json').write_text(json.dumps(CAPTIONS, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = [f'## {stem}\n\n{caption}\n' for stem, caption in CAPTIONS.items()]
    (FIG / 'figure_captions.md').write_text('\n'.join(lines), encoding='utf-8')
    print('All six figures and captions written to', FIG, flush=True)


if __name__ == '__main__':
    main()
