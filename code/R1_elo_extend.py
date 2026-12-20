"""
Extend ClubElo ratings beyond the last official snapshot (2026-09-01) using league results.

Matches.csv attaches to each match the latest twice-monthly ClubElo snapshot on or before
the match date, so the extension reproduces that definition: simulated snapshots on the
1st and 15th, each containing all league matches played strictly before that date.

Validation: start from the official 2024-09-01 snapshot (training period), simulate three
months of snapshots, and compare against the official ones. Parameters are chosen there,
never on 2025-26 or 2026-27 outcomes; 2025-26 is reported as an out-of-sample check.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('R1_SOURCE_DIR', ROOT / 'data'))
RESULTS = ROOT / 'results'
LEAGUES = ['E0', 'D1', 'SP1', 'F1', 'I1']


def load_fd(path):
    d = pd.read_csv(path, low_memory=False, encoding='utf-8-sig')
    d = d[d['Div'].isin(LEAGUES) & d['FTR'].notna()].copy()
    d['Date'] = pd.to_datetime(d['Date'], dayfirst=True)
    return d[['Div', 'Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR']]


def snapshot(elo, date):
    s = elo[elo['date'] == pd.Timestamp(date)]
    return dict(zip(s['club'], s['elo']))


def snapshot_dates(start, end):
    dates = []
    for m in pd.period_range(start, end, freq='M'):
        for day in (1, 15):
            t = pd.Timestamp(year=m.year, month=m.month, day=day)
            if pd.Timestamp(start) < t <= pd.Timestamp(end):
                dates.append(t)
    return dates


def goal_multiplier(gd):
    gd = abs(gd)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11 + gd) / 8


def simulate(start_ratings, matches, snap_dates, k, hfa):
    """Return {snapshot_date: ratings} built from matches strictly before each date."""
    r = dict(start_ratings)
    matches = matches.sort_values('Date')
    out, i, rows = {}, 0, matches.to_dict('records')
    for t in snap_dates:
        while i < len(rows) and rows[i]['Date'] < t:
            m = rows[i]
            h, a = m['HomeTeam'], m['AwayTeam']
            if h in r and a in r:
                we = 1 / (1 + 10 ** (-(r[h] + hfa - r[a]) / 400))
                w = {'H': 1.0, 'D': 0.5, 'A': 0.0}[m['FTR']]
                delta = k * goal_multiplier(m['FTHG'] - m['FTAG']) * (w - we)
                r[h] += delta
                r[a] -= delta
            i += 1
        out[t] = dict(r)
    return out


def compare(elo, sim, teams, start_ratings):
    rows = []
    for t, ratings in sim.items():
        official = snapshot(elo, t)
        common = [c for c in teams if c in official and c in ratings]
        err = np.array([ratings[c] - official[c] for c in common])
        naive = np.array([start_ratings[c] - official[c] for c in common])
        rows.append({'snapshot': t.date(), 'n_teams': len(common),
                     'MAE_extended': np.abs(err).mean(), 'MAE_carry_forward': np.abs(naive).mean(),
                     'max_abs_extended': np.abs(err).max()})
    return pd.DataFrame(rows)


def attach_prematch(matches, start_date, start_ratings, sim):
    snaps = {pd.Timestamp(start_date): start_ratings, **sim}
    keys = sorted(snaps)
    home, away = [], []
    for _, m in matches.iterrows():
        t = max(s for s in keys if s <= m['Date'])
        home.append(snaps[t].get(m['HomeTeam'], np.nan))
        away.append(snaps[t].get(m['AwayTeam'], np.nan))
    out = matches.copy()
    out['HomeElo'], out['AwayElo'] = home, away
    return out


def main():
    elo = pd.read_csv(DATA / 'EloRatings.csv')
    elo['date'] = pd.to_datetime(elo['date'])

    hist = pd.concat([load_fd(DATA / 'footballdata_uk_2020_2025.csv'),
                      load_fd(DATA / 'footballdata_uk_2025_26_full.csv')])

    def run_window(start, end, k, hfa):
        start_r = snapshot(elo, start)
        ms = hist[(hist['Date'] >= start) & (hist['Date'] < end)]
        teams = sorted(set(ms['HomeTeam']) | set(ms['AwayTeam']))
        sim = simulate(start_r, ms, snapshot_dates(start, end), k, hfa)
        return compare(elo, sim, teams, start_r)

    grid = []
    for k in (10, 15, 20, 25, 30, 40):
        for hfa in (0, 50, 75, 100):
            res = run_window('2024-09-01', '2024-12-01', k, hfa)
            grid.append({'K': k, 'HFA': hfa, 'MAE_mean': res['MAE_extended'].mean()})
    grid = pd.DataFrame(grid).sort_values('MAE_mean')
    k_best, hfa_best = int(grid.iloc[0]['K']), int(grid.iloc[0]['HFA'])
    print(grid.head(8).to_string(index=False))
    print(f'chosen on 2024-25 window: K={k_best}, HFA={hfa_best}')

    val_2425 = run_window('2024-09-01', '2024-12-01', k_best, hfa_best).assign(window='2024-25 (tuning)')
    val_2526 = run_window('2025-09-01', '2025-12-01', k_best, hfa_best).assign(window='2025-26 (check)')
    val = pd.concat([val_2425, val_2526])
    print(val.to_string(index=False))

    ext = pd.concat([load_fd(DATA / 'external_2026_27' / f'{lg}.csv') for lg in LEAGUES])
    start = '2026-09-01'
    start_r = snapshot(elo, start)
    end = ext['Date'].max() + pd.Timedelta(days=1)
    sim = simulate(start_r, ext[ext['Date'] >= start], snapshot_dates(start, end), k_best, hfa_best)

    pre = ext[ext['Date'] < start]
    post = ext[ext['Date'] >= start]
    m = pd.read_csv(DATA / 'Matches.csv', low_memory=False,
                    usecols=['Division', 'MatchDate', 'HomeTeam', 'AwayTeam', 'HomeElo', 'AwayElo'])
    m['MatchDate'] = pd.to_datetime(m['MatchDate'])
    m = m.rename(columns={'Division': 'Div', 'MatchDate': 'Date'})
    pre = pre.merge(m, on=['Div', 'Date', 'HomeTeam', 'AwayTeam'], how='left').assign(elo_source='official (Matches.csv)')
    post = attach_prematch(post, start, start_r, sim).assign(elo_source=f'extended from {start} (K={k_best}, HFA={hfa_best})')
    out = pd.concat([pre, post]).sort_values(['Date', 'Div']).reset_index(drop=True)

    out.to_csv(DATA / 'external_2026_27' / 'elo_2026_27.csv', index=False, encoding='utf-8-sig')
    val.to_csv(RESULTS / 'R1_elo_extension_validation.csv', index=False, encoding='utf-8-sig')
    grid.to_csv(RESULTS / 'R1_elo_extension_grid.csv', index=False, encoding='utf-8-sig')
    print(out.groupby('elo_source')[['HomeElo', 'AwayElo']].apply(lambda d: d.notna().mean()).round(3))
    print(f'external matches: {len(out)} ({out["Date"].min().date()} to {out["Date"].max().date()})')


if __name__ == '__main__':
    main()
