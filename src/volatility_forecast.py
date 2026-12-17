"""Сравнение HAR, GARCH и градиентного бустинга на общих датах."""

from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from statsmodels.stats.multitest import multipletests

from .band_experiment import BANDS, RISK, fit_forecasts, partitions
from .config import SECTOR_NAMES
from .research_models import FOLDS, bootstrap, loss
from .volatility_patterns import EXTRA_RISK

FEATURES = {'risk': RISK, 'bands': RISK + BANDS, 'ohlc': RISK + EXTRA_RISK}
MODELS = {'risk': 'Бустинг · история риска', 'bands': 'Бустинг · полосы',
          'ohlc': 'Бустинг · Yang–Zhang', 'har': 'HAR-подобная модель', 'garch': 'GARCH(1,1)'}


def forecast_frame(panel):
    fields = ['TRADEDATE', 'SECID', 'end10', 'future_var10']
    features = list(dict.fromkeys(c for group in FEATURES.values() for c in group))
    frame = panel[fields + features].replace([np.inf, -np.inf], np.nan).dropna(subset=fields+features)
    frame = frame.loc[frame.groupby('TRADEDATE').SECID.transform('size').eq(len(SECTOR_NAMES))].copy()
    frame['scale'] = ((frame.v5 + frame.v20)/2).clip(lower=1e-8)
    return frame.sort_values(['TRADEDATE', 'SECID']).reset_index(drop=True)


def garch_filter(squared, omega, alpha, beta, backcast):
    """h[t] зависит от r[t−1] и h[t−1]. Вход измеряется в процентах в квадрате."""
    signal = np.r_[backcast, squared[:-1]]
    return lfilter([1.], [1., -beta], omega + alpha*signal,
                   zi=[(1-alpha)*backcast - omega])[0]


def fit_garch(returns):
    squared = (100 * returns)**2
    backcast = max(squared.mean(), 1e-8)

    def objective(parameters):
        h = garch_filter(squared, *parameters, backcast)
        return .5 * np.mean(np.log(h) + squared/h)

    result = minimize(objective, [backcast*.07, .08, .85], method='SLSQP',
                      bounds=[(1e-8, None), (1e-5, .998), (0., .998)],
                      constraints=[{'type': 'ineq', 'fun': lambda p: .999 - p[1] - p[2]}],
                      options={'maxiter': 1000, 'ftol': 1e-10})
    if not result.success or result.x[1:].sum() >= 1 or not np.isfinite(result.fun):
        raise RuntimeError(f'GARCH не сошлась: {result.message}')
    return result.x, backcast


def garch_future(returns, parameters, backcast, horizon=10):
    squared = (100 * returns)**2
    omega, alpha, beta = parameters
    h = garch_filter(squared, omega, alpha, beta, backcast)
    ahead_one = omega + alpha*squared + beta*h
    persistence = alpha + beta
    long_run = omega/(1-persistence)
    return (long_run + (ahead_one-long_run)*np.mean(persistence**np.arange(horizon))) / 10000


def garch_predictions(panel, output, train_cutoff):
    fits, pieces = [], []
    for sector, history in panel.groupby('SECID'):
        g = history.loc[history.ret1.notna()].sort_values('TRADEDATE')
        training = g.loc[g.TRADEDATE.le(train_cutoff)]
        assert training.TRADEDATE.max() < output.TRADEDATE.min()
        parameters, backcast = fit_garch(training.ret1.to_numpy())
        future = g.loc[g.TRADEDATE.le(output.TRADEDATE.max())]
        values = garch_future(future.ret1.to_numpy(), parameters, backcast)
        pieces.append(pd.Series(values, index=pd.MultiIndex.from_frame(future[['SECID', 'TRADEDATE']])))
        fits.append(dict(sector=sector, cutoff=training.TRADEDATE.max(), n=len(training),
                         omega=parameters[0], alpha=parameters[1], beta=parameters[2]))
    values = pd.concat(pieces).reindex(pd.MultiIndex.from_frame(output[['SECID', 'TRADEDATE']]))
    if values.isna().any():
        raise ValueError('Неполная панель прогнозов GARCH')
    return values.to_numpy(), fits


def forecast_comparison(panel, dest, trials=60):
    dest.mkdir(parents=True, exist_ok=True)
    frame = forecast_frame(panel)
    folds, audit = partitions(frame)
    audit.to_csv(dest/'folds.csv', index=False)
    predictions = [frame.loc[valid, ['SECID','TRADEDATE','end10','future_var10']].assign(fold=start)
                   for (start, _), (_, valid) in zip(FOLDS, folds)]
    timings = fit_forecasts(frame, FEATURES, folds, predictions, dest, trials)
    fits = []
    for (train, _), output in zip(folds, predictions):
        cutoff = frame.loc[train, 'end10'].max()
        started = perf_counter()
        output['garch'], part = garch_predictions(panel, output, cutoff)
        timings.append(dict(model='garch', fold=output.fold.iloc[0], seconds=perf_counter()-started))
        fits.extend(dict(**row, fold=output.fold.iloc[0]) for row in part)
    pd.DataFrame(timings).to_csv(dest/'fit_timings.csv', index=False)
    pd.DataFrame(fits).to_csv(dest/'garch_fits.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(dest/'predictions.parquet', index=False)

    test = predictions[-1]
    scores, contrasts = [], []
    for sector, g in [('ALL', test), *test.groupby('SECID')]:
        errors = {name: loss(g.future_var10, g[name]) for name in MODELS}
        scores.extend(dict(sector=sector, model=name, dates=g.TRADEDATE.nunique(), qlike=error.mean())
                      for name, error in errors.items())
        for new, old in [('bands', 'risk'), ('ohlc', 'risk'), ('ohlc', 'bands'),
                         ('garch', 'har'), ('ohlc', 'har'), ('ohlc', 'garch')]:
            stats = bootstrap(errors[new]-errors[old], g.TRADEDATE, sorted(g.TRADEDATE.unique()))
            contrasts.append(dict(sector=sector, new=new, old=old, **stats))
    metrics = pd.DataFrame(scores)
    differences = pd.DataFrame(contrasts)
    for mask in [differences.sector.eq('ALL'), differences.sector.ne('ALL')]:
        differences.loc[mask, 'q_BY'] = multipletests(differences.loc[mask, 'p'], method='fdr_by')[1]
    metrics.to_csv(dest/'metrics.csv', index=False)
    differences.to_csv(dest/'contrasts.csv', index=False)
    return metrics, differences, test
