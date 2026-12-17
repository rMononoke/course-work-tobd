"""Пробои исторического диапазона и участие акций в отраслевом движении."""

from itertools import combinations

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from .config import SECTOR_NAMES
from .research_models import bootstrap

WINDOW = 20
HORIZONS = (5, 10, 20)
RANGE_FEATURES = ['range_position', 'range_width', 'range_up', 'range_down']
STOCK_COLUMNS = ['TRADEDATE', 'SECID', 'ORIGINAL_SECID', 'SECTOR_CODE', 'SEGMENT_ID', 'CLOSE']


def range_features(frame, groups):
    """Границы из предыдущих 20 закрытий внутри непрерывного ряда."""
    data = frame.sort_values(groups + ['TRADEDATE']).copy()
    close = data.CLOSE.where(data.CLOSE.gt(0))
    history = close.groupby([data[col] for col in groups]).shift()
    rolling = history.groupby([data[col] for col in groups]).rolling(WINDOW)
    upper = rolling.max().droplevel(list(range(len(groups))))
    lower = rolling.min().droplevel(list(range(len(groups))))
    data['range_upper'] = upper
    data['range_lower'] = lower
    data['range_ready'] = close.notna() & upper.notna() & lower.notna()
    width = upper - lower
    data['range_position'] = ((close - lower) / width.where(width.gt(0))).where(
        width.gt(0), .5 + np.sign(close - lower)
    ).where(data.range_ready)
    data['range_width'] = (width / ((upper + lower) / 2)).where(data.range_ready)
    data['range_up'] = data.range_ready & close.gt(upper)
    data['range_down'] = data.range_ready & close.lt(lower)
    return data


def prepare_stock_ranges(master):
    """Покрытие доступно на дату сигнала и учитывает разрывы торгов."""
    stocks = master[STOCK_COLUMNS].reset_index(drop=True)
    if stocks.duplicated(['SECID', 'TRADEDATE']).any():
        raise ValueError('Повторная дата акции в мастер-таблице')
    return range_features(stocks, ['SECID', 'SEGMENT_ID', 'ORIGINAL_SECID'])


def stock_coverage(stocks):
    return stocks.groupby('SECTOR_CODE').agg(
        акции=('SECID', 'nunique'), наблюдения=('TRADEDATE', 'size'),
        пригодные_наблюдения=('range_ready', 'sum'),
    ).rename(index=SECTOR_NAMES)


def match_breakouts(panel):
    """Определяет события независимо от исхода, затем подбирает прошлые дни."""
    coverage, events = [], []
    for sector, history in panel.groupby('SECID'):
        g = history.sort_values('TRADEDATE').reset_index(drop=True)
        directions = g.range_up.astype(int) - g.range_down.astype(int)
        # Состояние до дня пробоя. Доходность нормирована прошлым риском.
        v20 = g.v20.shift().where(lambda v: v.gt(0))
        covariates = pd.DataFrame({'log_var': np.log(v20),
                                   'trend': g.ret5.shift() / np.sqrt(5 * v20)})
        last = -10
        eligible = g.range_ready & g.end10.notna()
        recorded = {1: 0, -1: 0}
        for i in np.flatnonzero(directions):
            if i - last < 10:
                continue
            last = i
            if not eligible.iat[i]:
                continue
            direction = directions.iat[i]
            recorded[direction] += 1
            event = g.iloc[i]
            # Контрольный 20-дневный исход полностью завершён к дате события.
            pool = covariates.iloc[max(0, i - 120):max(0, i - 20)].loc[
                g.range_ready & directions.eq(0)
            ].dropna()
            if pool.empty or covariates.iloc[i].isna().any():
                continue
            distance = (pool - covariates.iloc[i]).abs().sum(axis=1)
            j = distance.idxmin()
            control = g.iloc[j]
            assert control.end20 < event.TRADEDATE
            assert directions.iat[j] == 0
            row = dict(sector=sector, date=event.TRADEDATE, control_date=control.TRADEDATE,
                       direction=direction, distance=distance.loc[j], close=event.CLOSE,
                       threshold=event.range_upper if direction == 1 else event.range_lower)
            for col in covariates:
                row[f'event_{col}'] = covariates.loc[i, col]
                row[f'control_{col}'] = covariates.loc[j, col]
            for h in HORIZONS:
                row[f'event_ret{h}'] = 100 * direction * event[f'future_ret{h}']
                row[f'control_ret{h}'] = 100 * direction * control[f'future_ret{h}']
                row[f'effect{h}'] = row[f'event_ret{h}'] - row[f'control_ret{h}']
            events.append(row)
        coverage.append(dict(sector=sector, dates=int(eligible.sum()),
                             up=recorded[1], down=recorded[-1]))
    return pd.DataFrame(coverage), pd.DataFrame(events)


def participation(events, stocks):
    """Доля однонаправленных пробоев акций на каждой из двух дат пары."""
    cols = ['TRADEDATE', 'SECTOR_CODE']
    ready = stocks[stocks.range_ready]
    totals = ready.groupby(cols).agg(available=('SECID', 'size'), up=('range_up', 'sum'),
                                     down=('range_down', 'sum'))
    pairs = events.copy()
    for prefix, date in [('event', 'date'), ('control', 'control_date')]:
        stats = totals.reindex(pd.MultiIndex.from_frame(pairs[[date, 'sector']])).reset_index(drop=True)
        hits = np.where(pairs.direction.eq(1), stats.up, stats.down)
        pairs[f'{prefix}_available'] = stats.available.fillna(0).astype(int)
        pairs[f'{prefix}_hits'] = pd.Series(hits, index=pairs.index).fillna(0).astype(int)
        pairs[f'{prefix}_share'] = 100 * hits / stats.available
    pairs['breadth_effect'] = pairs.event_share - pairs.control_share
    return pairs


def direct_sector_comparisons(pairs, calendar, field):
    """Разности средних по отраслям с общими блоками торговых дат."""
    daily = pairs.pivot_table(index='date', columns='sector', values=field,
                              aggfunc=['sum', 'count'], fill_value=0)
    daily = daily.reindex(calendar, fill_value=0)
    n = len(calendar)
    rng = np.random.default_rng(42)
    starts = rng.integers(n, size=(2000, (n + 19) // 20, 1))
    take = ((starts + np.arange(20)) % n).reshape(2000, -1)[:, :n]
    sums = daily['sum'].to_numpy()[take].sum(axis=1)
    counts = daily['count'].to_numpy()[take].sum(axis=1)
    simulated = pd.DataFrame(sums / np.where(counts > 0, counts, np.nan),
                             columns=daily['sum'].columns)
    means = pairs.groupby('sector')[field].mean()
    results = []
    for a, b in combinations(simulated.columns, 2):
        draws = (simulated[a] - simulated[b]).dropna()
        effect = means[a] - means[b]
        low, high = draws.quantile([.025, .975])
        p = (1 + (abs(draws - effect) >= abs(effect)).sum()) / (1 + len(draws))
        results.append(dict(first=a, second=b, outcome=field, mean=effect, low=low, high=high, p=p))
    return pd.DataFrame(results)


def run_range_study(panel, stocks, dest):
    dest.mkdir(parents=True, exist_ok=True)
    coverage, event_pairs = match_breakouts(panel)
    pairs = participation(event_pairs, stocks)
    calendar = sorted(panel.TRADEDATE.unique())
    rows, balance = [], []
    for sector, g in [('ALL', pairs), *pairs.groupby('sector')]:
        for outcome, block in [('effect5', 20), ('effect10', 20), ('effect20', 40),
                               ('effect10', 40), ('breadth_effect', 20), ('breadth_effect', 40)]:
            if g[outcome].notna().any():
                rows.append(dict(sector=sector, outcome=outcome, block=block,
                                 **bootstrap(g[outcome], g.date, calendar, block=block)))
        for col in ('log_var', 'trend'):
            a, b = g[f'event_{col}'], g[f'control_{col}']
            scale = np.sqrt((a.var() + b.var()) / 2)
            balance.append(dict(sector=sector, variable=col, pairs=len(g),
                                smd=(a.mean() - b.mean()) / scale))
    effects = pd.DataFrame(rows)
    primary = effects.block.eq(20) & effects.outcome.isin(['effect10', 'breadth_effect'])
    effects.loc[primary, 'q_BY'] = multipletests(effects.loc[primary, 'p'], method='fdr_by')[1]
    direct = pd.concat([direct_sector_comparisons(pairs, calendar, col)
                        for col in ('effect10', 'breadth_effect')], ignore_index=True)
    direct['q_BY'] = multipletests(direct.p, method='fdr_by')[1]

    coverage.to_csv(dest/'coverage.csv', index=False)
    pairs.to_parquet(dest/'matched_breakouts.parquet', index=False)
    stocks.loc[stocks.range_ready, STOCK_COLUMNS + RANGE_FEATURES].to_parquet(
        dest/'eligible_stock_days.parquet', index=False
    )
    effects.to_csv(dest/'effects.csv', index=False)
    pd.DataFrame(balance).to_csv(dest/'match_balance.csv', index=False)
    direct.to_csv(dest/'sector_contrasts.csv', index=False)
    return coverage, pairs, effects, direct
