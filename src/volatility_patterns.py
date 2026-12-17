"""Дневные паттерны индексов и внутрисессионная дисперсия акций."""

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from .range_study import HORIZONS, direct_sector_comparisons
from .research_models import bootstrap

WINDOW = 20
HISTORY = 120
MIN_HISTORY = 100
METHODS = {'bollinger': 'Ширина полос Боллинджера', 'closing': 'Волатильность по закрытиям',
           'yang_zhang': 'Волатильность Yang–Zhang'}
EXTRA_RISK = ['yz_over_close', 'yz_open_share', 'yz_low', 'yz_high']
STOCK_DAILY = ['SECID', 'ORIGINAL_SECID', 'SECTOR_CODE', 'TRADEDATE', 'CLOSE',
               'SEGMENT_ID', 'IS_HOURLY_COMPLETE', 'MISSING_MARKET_SESSIONS']
STOCK_HOURLY = ['SECID', 'ORIGINAL_SECID', 'TRADEDATE', 'CALENDAR_DATE',
                'begin', 'end', 'open', 'close']


def historical_quantile(values, q):
    past = values.shift()
    return past.rolling(HISTORY, min_periods=MIN_HISTORY).quantile(q).where(
        np.arange(len(values)) >= HISTORY
    )


def yang_zhang(frame):
    """Двадцать валидных OHLC подряд. На невалидной свече оценка отсутствует."""
    o, h, low, c = (np.log(frame[col].where(frame[col].gt(0))) for col in ('OPEN', 'HIGH', 'LOW', 'CLOSE'))
    valid = ~frame.ohlc_suspect
    overnight = (o - c.shift()).where(valid).rolling(WINDOW).var(ddof=1)
    intraday = (c - o).where(valid).rolling(WINDOW).var(ddof=1)
    rogers_satchell = ((h-o)*(h-c) + (low-o)*(low-c)).where(valid).rolling(WINDOW).mean()
    weight = .34 / (1.34 + (WINDOW + 1)/(WINDOW - 1))
    variance = overnight + weight*intraday + (1-weight)*rogers_satchell
    return variance, overnight / variance.where(variance.gt(0))


def index_volatility(panel):
    parts = []
    for _, history in panel.groupby('SECID', sort=False):
        g = history.sort_values('TRADEDATE').copy()
        variance, g['yz_open_share'] = yang_zhang(g)
        g['yz_over_close'] = np.log(variance.where(variance.gt(0)) / g.v20.where(g.v20.gt(0)))
        measures = {'bollinger': g.bw, 'closing': np.sqrt(g.v20), 'yang_zhang': np.sqrt(variance)}
        for name, measure in measures.items():
            g[name] = measure
            for side, quantile in [('low', .10), ('high', .90)]:
                threshold = historical_quantile(measure, quantile)
                g[f'{name}_{side}_threshold'] = threshold
                ready = measure.notna() & threshold.notna()
                flag = measure.le(threshold) if side == 'low' else measure.ge(threshold)
                # Пропуск сохраняется как отсутствие классификации.
                g[f'{name}_{side}'] = flag.astype('boolean').where(ready)
            low = g[f'{name}_low']
            g[f'{name}_entry'] = (low.eq(True) & low.shift().eq(False)).fillna(False)
        g['yz_low'] = g.yang_zhang_low.astype('Float64')
        g['yz_high'] = g.yang_zhang_high.astype('Float64')
        g['common_ready'] = g[[f'{m}_low' for m in METHODS]].notna().all(axis=1)
        for h in HORIZONS:
            # Будущий средний квадрат сравнивается с прошлой мерой того же горизонта.
            trailing = g.ret1.pow(2).rolling(h).mean()
            g[f'high_threshold{h}'] = historical_quantile(trailing, .90)
        parts.append(g)
    result = pd.concat(parts, ignore_index=True)
    result['common_ready'] = result.groupby('TRADEDATE').common_ready.transform('all')
    return result


def event_pairs(panel):
    """Один и тот же протокол сопоставления для всех детекторов и горизонтов."""
    rows, counts = [], []
    for sector, history in panel.groupby('SECID'):
        g = history.sort_values('TRADEDATE').reset_index(drop=True)
        v20 = g.v20.shift().where(lambda v: v.gt(0))
        covariates = pd.DataFrame({'log_var': np.log(v20), 'trend': g.ret5.shift()/np.sqrt(5*v20)})
        common = g.common_ready & covariates.notna().all(axis=1) & g.high_threshold10.notna()
        # Все методы и горизонты используют одинаковое окно наблюдения.
        outcome_ready = g.end20.notna()
        for method in METHODS:
            low = g[f'{method}_low']
            entries = g[f'{method}_entry'] & common
            last = -20
            kept = 0
            for i in np.flatnonzero(entries):
                if i-last < 20:
                    continue
                last = i
                if not outcome_ready.iat[i]:
                    continue
                kept += 1
                pool = covariates.iloc[max(0, i-120):max(0, i-20)].loc[common & low.eq(False)]
                if pool.empty:
                    continue
                distance = (pool - covariates.iloc[i]).abs().sum(axis=1)
                j = distance.idxmin()
                event, control = g.iloc[i], g.iloc[j]
                assert control.end20 < event.TRADEDATE
                row = dict(sector=sector, method=method, date=event.TRADEDATE, control_date=control.TRADEDATE,
                           control_end=control.end20, distance=distance.loc[j])
                for field in covariates:
                    row[f'event_{field}'] = covariates.at[i, field]
                    row[f'control_{field}'] = covariates.at[j, field]
                for h in HORIZONS:
                    a, b = [max(x[f'future_var{h}'], 1e-12) for x in (event, control)]
                    row[f'log_ratio{h}'] = np.log(a / b)
                    row[f'high_effect{h}'] = 100*(int(a > event[f'high_threshold{h}']) -
                                                 int(b > control[f'high_threshold{h}']))
                rows.append(row)
            counts.append(dict(sector=sector, method=method, dates=int((common & outcome_ready).sum()),
                               low_days=int((common & outcome_ready & low.eq(True)).sum()),
                               entries=kept))
    return pd.DataFrame(rows), pd.DataFrame(counts)


def detector_study(panel):
    pairs, counts = event_pairs(panel)
    calendar = sorted(panel.TRADEDATE.unique())
    effects, balance = [], []
    for method, all_pairs in pairs.groupby('method'):
        for sector, group in [('ALL', all_pairs), *all_pairs.groupby('sector')]:
            for h in HORIZONS:
                for outcome in ('log_ratio', 'high_effect'):
                    for block in (20, 40) if h == 10 else (max(20, 2*h),):
                        stats = bootstrap(group[f'{outcome}{h}'], group.date, calendar, block)
                        effects.append(dict(method=method, sector=sector, horizon=h, outcome=outcome,
                                            block=block, **stats))
            for field in ('log_var', 'trend'):
                a, b = group[f'event_{field}'], group[f'control_{field}']
                scale = np.sqrt((a.var()+b.var())/2)
                balance.append(dict(method=method, sector=sector, field=field,
                                    smd=(a.mean()-b.mean())/scale))
    effects = pd.DataFrame(effects)
    primary = effects.horizon.eq(10) & effects.block.eq(20)
    effects.loc[primary, 'q_BY'] = multipletests(effects.loc[primary, 'p'], method='fdr_by')[1]
    direct = []
    for scope, label, groups, grouping in [
        ('отрасли', 'method', pairs.groupby('method'), 'sector'),
        ('детекторы', 'sector', pairs.groupby('sector'), 'method'),
    ]:
        for name, group in groups:
            comparable = group if grouping == 'sector' else group.rename(
                columns={'sector': 'index_code', 'method': 'sector'}
            )
            for field in ('log_ratio10', 'high_effect10'):
                result = direct_sector_comparisons(comparable, calendar, field)
                if not result.empty:
                    direct.append(result.assign(scope=scope, stratum=name))
    contrasts = pd.concat(direct, ignore_index=True)
    contrasts['q_BY'] = multipletests(contrasts.p, method='fdr_by')[1]
    return counts, pairs, effects, pd.DataFrame(balance), contrasts


def persistence(panel):
    """Автокорреляция абсолютных доходностей и завершённые периоды высокого риска."""
    correlations, spells = [], []
    for sector, g in panel.groupby('SECID'):
        g = g.sort_values('TRADEDATE')
        for lag in (1, 2, 5, 10, 20):
            correlations.append(dict(sector=sector, lag=lag,
                                     returns=g.ret1.autocorr(lag), absolute=g.ret1.abs().autocorr(lag)))
        for method in METHODS:
            high = g[f'{method}_high']
            length = 0
            complete_start = False
            previous = pd.NA
            for state in high:
                if pd.isna(state):
                    length, complete_start = 0, False
                elif state:
                    if length == 0:
                        complete_start = pd.notna(previous) and not previous
                    length += 1
                else:
                    if length and complete_start:
                        spells.append(dict(sector=sector, method=method, sessions=length))
                    length = 0
                previous = state
    return pd.DataFrame(correlations), pd.DataFrame(spells)


def stock_intraday(daily, hourly):
    """Общее московское окно 10:00–18:00 с восьмью смежными часовыми барами."""
    keys = ['SECID', 'ORIGINAL_SECID', 'TRADEDATE']
    source = hourly.sort_values('begin')
    grouped = source.groupby(keys)
    coverage = grouped.agg(first_open=('open', 'first'), has_other_date=('CALENDAR_DATE', 'nunique'),
                           actual_first_date=('CALENDAR_DATE', 'first'))
    window = source.loc[source.CALENDAR_DATE.eq(source.TRADEDATE) & source.begin.dt.hour.between(10, 17) &
                        source.begin.eq(source.begin.dt.floor('h')) &
                        source.end.ge(source.begin + pd.Timedelta(minutes=59)) &
                        source.end.lt(source.begin + pd.Timedelta(hours=1))].copy()
    if window.duplicated(keys + ['begin']).any():
        raise ValueError('Повторная часовая свеча')
    group = window.groupby(keys)
    previous = group.close.shift()
    # Остаток между соседними барами относится к внутрисессионному движению.
    r = np.log(window.close / previous.fillna(window.open))
    window['down'] = r.clip(upper=0).pow(2)
    window['up'] = r.clip(lower=0).pow(2)
    realized = window.groupby(keys).agg(hours=('begin', 'size'), down=('down', 'sum'), up=('up', 'sum'))
    data = daily.sort_values(['SECID', 'TRADEDATE']).merge(coverage.join(realized), on=keys,
                                                          how='left', validate='1:1')
    data['hours'] = data.hours.fillna(0).astype(int)
    data['eligible'] = (data.hours.eq(8) & data.IS_HOURLY_COMPLETE.eq(1) &
                        data.has_other_date.eq(1) & data.actual_first_date.eq(data.TRADEDATE))
    prev = data.groupby(['SECID', 'SEGMENT_ID', 'ORIGINAL_SECID']).CLOSE.shift()
    data['opening_var'] = np.log(data.first_open / prev).pow(2).where(
        data.eligible & data.MISSING_MARKET_SESSIONS.eq(0)
    )
    for field in ('down', 'up'):
        data[field] = data[field].where(data.eligible)
    data['intraday_var'] = data.down + data.up
    data['down_share'] = data.down / data.intraday_var.where(data.intraday_var.gt(0))
    return data


def stock_shocks(data):
    data = data.copy()
    by_stock = data.groupby(['SECID', 'SEGMENT_ID', 'ORIGINAL_SECID'])
    for measure, name in [('opening_var', 'opening'), ('intraday_var', 'intraday')]:
        cutoff = by_stock[measure].transform(lambda s: historical_quantile(s, .90))
        data[f'{name}_spike'] = data[measure].gt(cutoff).astype('boolean').where(
            data[measure].notna() & cutoff.notna()
        )
    both = data.dropna(subset=['opening_spike', 'intraday_spike']).copy()
    both['both'] = both.opening_spike & both.intraday_spike
    both['opening_only'] = both.opening_spike & ~both.intraday_spike
    both['intraday_only'] = both.intraday_spike & ~both.opening_spike
    summary = both.groupby('SECTOR_CODE').agg(
        eligible=('SECID', 'size'), stocks=('SECID', 'nunique'),
        opening_only=('opening_only', 'sum'), intraday_only=('intraday_only', 'sum'), both=('both', 'sum'),
    )
    summary['down_share_spikes'] = both.loc[both.intraday_spike].groupby('SECTOR_CODE').down_share.mean()
    return data, summary.reset_index()


def close_match_sensitivity(pairs, calendar):
    """Проверка оценок при ограничении суммы различий ковариат."""
    rows = []
    nearby = pairs.loc[pairs.distance.le(.5)]
    for method, group in nearby.groupby('method'):
        stats = bootstrap(group.log_ratio10, group.date, calendar, block=20)
        a, b = group.event_log_var, group.control_log_var
        scale = np.sqrt((a.var()+b.var())/2)
        rows.append(dict(method=method, distance_max=.5, risk_smd=(a.mean()-b.mean())/scale, **stats))
    return pd.DataFrame(rows)
