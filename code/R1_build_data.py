"""
Step 1 of the R1 pipeline: build one match-level table for all periods with identical rules.

Periods: warmup 2019-20 (history only), train 2020-21..2024-25, test 2025-26, external 2026-27.
Every engineered feature for a match uses only league matches played on earlier dates.
"""
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('R1_SOURCE_DIR', ROOT / 'data'))
OUT = ROOT / 'data'
LEAGUES = ['E0', 'D1', 'SP1', 'F1', 'I1']
RESULT_COLS = ['Div', 'Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR']
MATCH_STATS = ['Time', 'HTHG', 'HTAG', 'HTR', 'Referee', 'HS', 'AS', 'HST', 'AST', 'HF', 'AF',
               'HC', 'AC', 'HY', 'AY', 'HR', 'AR']
KAGGLE_ALIASES = {'MGladbach': "M'gladbach", 'Nottm Forest': "Nott'm Forest"}
ELO_CANDIDATES = {"M'gladbach": ["M'gladbach", 'MGladbach'], "Nott'm Forest": ["Nott'm Forest", 'Nottm Forest']}


def league_files(folder):
    # Windows globbing is case-insensitive, so list the five league files explicitly
    # to avoid also matching elo_2026_27.csv in the external folder.
    return [DATA / folder / f'{lg}.csv' for lg in LEAGUES]


def season_of(d):
    y = d.year if d.month >= 7 else d.year - 1
    return f'{y}-{str(y + 1)[2:]}'


def load_fd(paths, period):
    frames = []
    for p in paths:
        d = pd.read_csv(p, low_memory=False, encoding='utf-8-sig')
        d = d[d['Div'].isin(LEAGUES) & d['FTR'].isin(['H', 'D', 'A'])].copy()
        d['Date'] = pd.to_datetime(d['Date'], format='%d/%m/%Y')
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d['period'] = period
    return d


def odds_columns(train, test, external):
    excluded = set(RESULT_COLS + MATCH_STATS + ['Season', 'period'])
    common = [c for c in train.columns if c in test.columns and c in external.columns and c not in excluded]
    numeric = [c for c in common if pd.api.types.is_numeric_dtype(train[c])]
    return [c for c in numeric if train[c].isna().mean() <= 0.5]


ODDS_MARKETS = {'1X2 pre-closing': ['H', 'D', 'A'], '1X2 closing': ['CH', 'CD', 'CA'],
                'O/U 2.5 pre-closing': ['>2.5', '<2.5'], 'O/U 2.5 closing': ['C>2.5', 'C<2.5'],
                'Asian handicap pre-closing': ['AHH', 'AHA'], 'Asian handicap closing': ['CAHH', 'CAHA']}


def clean_odds(df):
    """Blank a market's prices when they are internally impossible: a best price more than twice
    the market average, or market-average prices with negative overround. Outcomes are not used."""
    report = {}
    for market, sfx in ODDS_MARKETS.items():
        avg = df[[f'Avg{s}' for s in sfx]]
        ratio = (df[[f'Max{s}' for s in sfx]].to_numpy() / avg.to_numpy()).max(axis=1)
        bad = (ratio > 2) | ((1.0 / avg).sum(axis=1, min_count=len(sfx)) < 1)
        cols = [f'{b}{s}' for b in ('B365', 'BW', 'Max', 'Avg') for s in sfx if f'{b}{s}' in df.columns]
        df.loc[bad, cols] = np.nan
        report[market] = df.loc[bad, 'period'].value_counts().to_dict()
    return df, report


def add_implied_probs(df):
    for tag, cols in (('pre', ['AvgH', 'AvgD', 'AvgA']), ('close', ['AvgCH', 'AvgCD', 'AvgCA'])):
        inv = 1.0 / df[cols]
        inv.columns = ['H', 'D', 'A']
        norm = inv.div(inv.sum(axis=1), axis=0)
        for k in 'HDA':
            df[f'Imp_{tag}_{k}'] = norm[k]
        df[f'Overround_{tag}'] = inv.sum(axis=1) - 1
    return df


def attach_elo(df):
    m = pd.read_csv(DATA / 'Matches.csv', low_memory=False,
                    usecols=['Division', 'MatchDate', 'HomeTeam', 'AwayTeam', 'HomeElo', 'AwayElo'])
    m = m.rename(columns={'Division': 'Div', 'MatchDate': 'Date'})
    m['Date'] = pd.to_datetime(m['Date'])
    m = m[m['Div'].isin(LEAGUES) & (m['Date'] >= '2019-07-01')]
    for c in ('HomeTeam', 'AwayTeam'):
        m[c] = m[c].replace(KAGGLE_ALIASES)
    m = m.drop_duplicates(['Div', 'Date', 'HomeTeam', 'AwayTeam'])
    df = df.merge(m, on=['Div', 'Date', 'HomeTeam', 'AwayTeam'], how='left')
    df['elo_source'] = np.where(df['HomeElo'].notna() & df['AwayElo'].notna(), 'Matches.csv', None)

    snaps = pd.read_csv(DATA / 'EloRatings.csv')
    snaps['date'] = pd.to_datetime(snaps['date'])
    by_club = {c: g.sort_values('date') for c, g in snaps.groupby('club')}

    def as_of(team, date):
        best = None
        for name in ELO_CANDIDATES.get(team, [team]):
            g = by_club.get(name)
            if g is None:
                continue
            g = g[g['date'] <= date]
            if len(g) and (best is None or g['date'].iloc[-1] > best[0]):
                best = (g['date'].iloc[-1], g['elo'].iloc[-1])
        return np.nan if best is None else best[1]

    ext = pd.read_csv(DATA / 'external_2026_27' / 'elo_2026_27.csv', encoding='utf-8-sig')
    ext['Date'] = pd.to_datetime(ext['Date'])
    ext = ext.set_index(['Div', 'Date', 'HomeTeam', 'AwayTeam'])

    for i in df.index[df['elo_source'].isna()]:
        r = df.loc[i]
        key = (r['Div'], r['Date'], r['HomeTeam'], r['AwayTeam'])
        if r['period'] == 'external' and key in ext.index:
            e = ext.loc[key]
            df.loc[i, ['HomeElo', 'AwayElo', 'elo_source']] = [e['HomeElo'], e['AwayElo'], e['elo_source']]
        else:
            df.loc[i, 'HomeElo'] = as_of(r['HomeTeam'], r['Date'])
            df.loc[i, 'AwayElo'] = as_of(r['AwayTeam'], r['Date'])
            df.loc[i, 'elo_source'] = 'EloRatings.csv snapshot (as-of)'
    df['ELO_Diff'] = df['HomeElo'] - df['AwayElo']
    df['ELO_Sum'] = df['HomeElo'] + df['AwayElo']
    return df


def history_features(df):
    """Single chronological pass; features for a date use only results from earlier dates."""
    team_hist = defaultdict(list)   # team -> [(date, gf, ga, pts, is_home)]
    pair_hist = defaultdict(list)   # frozenset -> [(home_team, hg, ag, ftr)]
    pts_of = {'H': (3, 0), 'D': (1, 1), 'A': (0, 3)}
    feats = {}

    def window(team, k):
        h = team_hist[team][-k:]
        if not h:
            return np.nan, np.nan, np.nan
        return (np.mean([x[1] for x in h]), np.mean([x[2] for x in h]),
                np.mean([x[3] == 3 for x in h]))

    def form(team, k):
        h = team_hist[team]
        return float(sum(x[3] for x in h[-k:])) if len(h) >= k else np.nan

    for date, day in df.sort_values('Date').groupby('Date', sort=True):
        for i, r in day.iterrows():
            h, a = r['HomeTeam'], r['AwayTeam']
            f = {}
            for side, team in (('Home', h), ('Away', a)):
                for k in (5, 10):
                    gs, gc, wr = window(team, k)
                    f[f'{side}_L{k}_GoalsScored'], f[f'{side}_L{k}_GoalsConceded'], f[f'{side}_L{k}_WinRate'] = gs, gc, wr
                for k in (3, 5):
                    f[f'Form{k}{side}'] = form(team, k)
                prev = team_hist[team]
                f[f'{side}Rest'] = (date - prev[-1][0]).days if prev else np.nan
            f['Form3_Diff'] = f['Form3Home'] - f['Form3Away']
            f['Form5_Diff'] = f['Form5Home'] - f['Form5Away']

            hh = [x for x in team_hist[h] if x[4]][-20:]
            aa = [x for x in team_hist[a] if not x[4]][-20:]
            f['Home_AtHome_WinRate'] = np.mean([x[3] == 3 for x in hh]) if hh else np.nan
            f['Home_AtHome_Goals'] = np.mean([x[1] for x in hh]) if hh else np.nan
            f['Away_AtAway_WinRate'] = np.mean([x[3] == 3 for x in aa]) if aa else np.nan
            f['Away_AtAway_Goals'] = np.mean([x[1] for x in aa]) if aa else np.nan

            meet = pair_hist[frozenset((h, a))][-10:]
            f['H2H_Matches'] = len(meet)
            if meet:
                gf = [m[1] if m[0] == h else m[2] for m in meet]
                ga = [m[2] if m[0] == h else m[1] for m in meet]
                f['H2H_HomeWinRate'] = np.mean([x > y for x, y in zip(gf, ga)])
                f['H2H_DrawRate'] = np.mean([m[3] == 'D' for m in meet])
                f['H2H_HomeGoals_Avg'], f['H2H_AwayGoals_Avg'] = np.mean(gf), np.mean(ga)
            else:
                f['H2H_HomeWinRate'] = f['H2H_DrawRate'] = f['H2H_HomeGoals_Avg'] = f['H2H_AwayGoals_Avg'] = np.nan
            feats[i] = f

        for _, r in day.iterrows():
            ph, pa = pts_of[r['FTR']]
            team_hist[r['HomeTeam']].append((date, r['FTHG'], r['FTAG'], ph, True))
            team_hist[r['AwayTeam']].append((date, r['FTAG'], r['FTHG'], pa, False))
            pair_hist[frozenset((r['HomeTeam'], r['AwayTeam']))].append(
                (r['HomeTeam'], r['FTHG'], r['FTAG'], r['FTR']))

    return df.join(pd.DataFrame.from_dict(feats, orient='index'))


def main():
    warm = load_fd(league_files('warmup_2019_20'), 'warmup')
    train = load_fd([DATA / 'footballdata_uk_2020_2025.csv'], 'train')
    test = load_fd([DATA / 'footballdata_uk_2025_26_full.csv'], 'test')
    ext = load_fd(league_files('external_2026_27'), 'external')
    print(f'loaded: warmup {len(warm)}, train {len(train)}, test {len(test)}, external {len(ext)}', flush=True)

    odds = odds_columns(train, test, ext)
    keep = RESULT_COLS + ['period'] + odds
    df = pd.concat([d.reindex(columns=keep) for d in (warm, train, test, ext)], ignore_index=True)
    df['Season'] = df['Date'].map(season_of)
    df, odds_report = clean_odds(df)
    df = add_implied_probs(df)
    print(f'odds columns kept: {len(odds)}', flush=True)
    print(f'markets blanked as internally impossible: {odds_report}', flush=True)

    df = attach_elo(df)
    print('elo attached', flush=True)
    df = history_features(df)
    print('history features built', flush=True)

    families = {
        'bookmaker odds': odds + [c for c in df.columns if c.startswith(('Imp_', 'Overround_'))],
        'team strength (Elo)': ['HomeElo', 'AwayElo', 'ELO_Diff', 'ELO_Sum'],
        'recent form': [c for c in df.columns if c.startswith(('Home_L', 'Away_L', 'Form'))]
                       + ['Home_AtHome_WinRate', 'Home_AtHome_Goals', 'Away_AtAway_WinRate', 'Away_AtAway_Goals'],
        'head-to-head': ['H2H_Matches', 'H2H_HomeWinRate', 'H2H_DrawRate', 'H2H_HomeGoals_Avg', 'H2H_AwayGoals_Avg'],
    }
    df = df.sort_values(['Date', 'Div', 'HomeTeam']).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / 'R1_matches.csv', index=False, encoding='utf-8-sig')
    (OUT / 'R1_feature_families.json').write_text(json.dumps(families, indent=1, ensure_ascii=False), encoding='utf-8')

    feats = sum(families.values(), [])
    print(f'features: {len(feats)} ({ {k: len(v) for k, v in families.items()} })')
    print(df.groupby('period').agg(n=('FTR', 'size'), start=('Date', 'min'), end=('Date', 'max'),
                                   draw_rate=('FTR', lambda s: (s == 'D').mean())).to_string())
    print(df.groupby('period')['HomeElo'].apply(lambda s: s.notna().mean()).round(4).to_string())
    print(df.groupby(['period', 'elo_source']).size().to_string())


if __name__ == '__main__':
    main()
