"""Парное сравнение наборов признаков на общей панели пяти индексов."""
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import GammaRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from .config import SECTOR_NAMES
from .research_models import FOLDS, bootstrap, loss

RISK = ['v1', 'v5', 'v20']
BANDS = ['bw', 'pct', 'squeeze', 'breakout_up', 'breakout_down']
NAMES = {'risk': 'Прошлый риск', 'own': 'Риск и свои полосы', 'peers': 'С полосами других отраслей',
         'har': 'HAR-подобная модель', 'blend': 'Среднее HAR и своих полос'}


def design(panel):
    keys = ['TRADEDATE', 'SECID']
    frame = panel[keys + RISK + BANDS + ['end10', 'future_var10']].copy()
    # Сортируем четыре соседние отрасли по текущей ширине, сохраняя вместе
    # все признаки одной отрасли. Отсутствие собственной отрасли в матрице
    # не кодирует её название. Равенства разрешаются по тикеру индекса.
    peers = []
    for sector in SECTOR_NAMES:
        other = frame[frame.SECID.ne(sector)].sort_values(['TRADEDATE', 'bw', 'SECID'])
        ranks = other.groupby('TRADEDATE').cumcount() + 1
        wide = other.assign(rank=ranks).pivot(index='TRADEDATE', columns='rank', values=BANDS)
        wide.columns = [f'peer{rank}_{name}' for name, rank in wide.columns]
        peers.append(wide.assign(SECID=sector).reset_index())
    frame = frame.merge(pd.concat(peers), on=keys, validate='1:1')
    extra = [c for c in frame if c.startswith('peer')]
    groups = {'risk': RISK, 'own': RISK+BANDS, 'peers': RISK+BANDS+extra}
    frame = frame.dropna().sort_values(keys)
    frame = frame[frame.groupby('TRADEDATE').SECID.transform('size').eq(len(SECTOR_NAMES))].copy()
    frame['scale'] = ((frame.v5 + frame.v20) / 2).clip(lower=1e-8)
    return frame.reset_index(drop=True), groups


def partitions(frame):
    folds, audit = [], []
    for start, stop in FOLDS:
        a, b = pd.Timestamp(start), pd.Timestamp(stop)
        train = frame.index[frame.end10.lt(a)].to_numpy()
        valid = frame.index[frame.TRADEDATE.ge(a) & frame.end10.lt(b)].to_numpy()
        t, v = frame.loc[train], frame.loc[valid]
        assert t.end10.max() < v.TRADEDATE.min() and v.end10.max() < b
        assert t.TRADEDATE.max() < v.TRADEDATE.min()
        folds.append((train, valid))
        audit.append(dict(start=start, stop=stop, train=len(t), valid=len(v),
                          last_train_outcome=t.end10.max(), first_prediction=v.TRADEDATE.min(),
                          last_valid_outcome=v.end10.max()))
    return folds, pd.DataFrame(audit)


def parameters(trial):
    return dict(max_iter=trial.suggest_int('max_iter', 100, 700, step=50),
                max_leaf_nodes=trial.suggest_int('max_leaf_nodes', 5, 31),
                min_samples_leaf=trial.suggest_int('min_samples_leaf', 20, 120),
                learning_rate=trial.suggest_float('learning_rate', .015, .15, log=True),
                l2_regularization=trial.suggest_float('l2_regularization', .01, 20, log=True))


def boost_predict(x, y, scale, fold, params):
    train, valid = fold
    model = HistGradientBoostingRegressor(**params, loss='poisson', early_stopping=False, random_state=42)
    model.fit(x[train], y[train] / scale[train])
    return np.maximum(model.predict(x[valid]) * scale[valid], 1e-10)


def run_experiment(panel, dest, trials=60):
    dest.mkdir(parents=True, exist_ok=True)
    frame, groups = design(panel)
    folds, audit = partitions(frame)
    audit.to_csv(dest/'folds.csv', index=False)
    y, scale = frame.future_var10.to_numpy(), frame.scale.to_numpy()
    predictions = []
    for (start, _), (_, valid) in zip(FOLDS, folds):
        predictions.append(frame.loc[valid, ['SECID','TRADEDATE','end10','future_var10']].assign(fold=start))
    timings = []
    for name, cols in groups.items():
        started = perf_counter()
        x = frame[cols].to_numpy(dtype=float)
        def objective(trial):
            params = parameters(trial)
            return np.mean([loss(y[valid], boost_predict(x, y, scale, (train, valid), params)).mean()
                            for train, valid in folds[:-1]])
        study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=trials)
        study.trials_dataframe().to_csv(dest/f'trials_{name}.csv', index=False)
        for fold, output in zip(folds, predictions):
            output[name] = boost_predict(x, y, scale, fold, study.best_params)
        timings.append(dict(model=name, seconds=perf_counter()-started, features=len(cols),
                            trials=trials, development_qlike=study.best_value))
    pd.DataFrame(timings).to_csv(dest/'search.csv', index=False)
    log_risk = np.log(frame[RISK].clip(lower=1e-9))
    for (train, valid), output in zip(folds, predictions):
        har = make_pipeline(StandardScaler(), GammaRegressor(alpha=.15, max_iter=500))
        har.fit(log_risk.iloc[train], y[train].clip(1e-12) * 10000)
        output['har'] = har.predict(log_risk.iloc[valid]) / 10000
    dev = pd.concat(predictions[:-1]).copy()
    dev['blend'] = (dev.own + dev.har) / 2
    checks = []
    for start, g in dev.groupby('fold'):
        losses = {m: loss(g.future_var10, g[m]) for m in ['own','har','blend']}
        checks.append(dict(fold=start, dates=g.TRADEDATE.nunique(),
                           own_wins=(losses['own'] < losses['har']).mean(),
                           har_wins=(losses['har'] < losses['own']).mean(),
                           **{m:value.mean() for m,value in losses.items()}))
    checks = pd.DataFrame(checks)
    # Правило фиксировано до чтения ошибок 2026 года. Равный вес кварталов.
    eligible = ((checks[['own_wins','har_wins']] > 0).all().all() and
                checks.blend.mean() < min(checks.own.mean(), checks.har.mean()))
    test = predictions[-1].copy()
    models = list(groups) + ['har']
    if eligible:
        test['blend'] = (test.own + test.har) / 2
        models.append('blend')
    checks.assign(ensemble_selected=eligible).to_csv(dest/'ensemble_development.csv', index=False)
    pd.concat([dev, test]).to_parquet(dest/'predictions.parquet', index=False)
    comparisons, metrics = [], []
    for sector, g in [('ALL', test), *test.groupby('SECID')]:
        errors = {m: loss(g.future_var10, g[m]) for m in models}
        metrics.extend(dict(sector=sector, model=m, dates=g.TRADEDATE.nunique(), qlike=v.mean())
                       for m,v in errors.items())
        contrasts = [('own','risk'), ('peers','own')]
        if eligible:
            contrasts += [('blend','own'), ('blend','har')]
        for new, old in contrasts:
            stats = bootstrap(errors[new]-errors[old], g.TRADEDATE, sorted(g.TRADEDATE.unique()), block=20)
            comparisons.append(dict(sector=sector, new=new, old=old, **stats))
    metrics = pd.DataFrame(metrics)
    diff = pd.DataFrame(comparisons)
    for is_sector in [True, False]:
        for ensemble in [True, False]:
            mask = diff.sector.ne('ALL').eq(is_sector) & diff.new.eq('blend').eq(ensemble)
            if mask.any():
                diff.loc[mask,'q_BH'] = multipletests(diff.loc[mask,'p'], method='fdr_bh')[1]
    diff.to_csv(dest/'contrasts.csv', index=False)
    metrics.to_csv(dest/'metrics.csv', index=False)
    return metrics, diff, checks, eligible


def plot_contrasts(diff, dest):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True, sharey=True, layout='constrained')
    for ax, name, title in zip(axes, ['own','peers'], ['Добавили полосы своей отрасли',
                                                       'Затем добавили полосы четырёх других']):
        rows = diff[diff.new.eq(name)].set_index('sector').loc[list(SECTOR_NAMES)]
        for i, row in enumerate(rows.itertuples()):
            ax.plot([row.low, row.high], [i,i], color='#587184', lw=2)
            ax.scatter(row.mean, i, color='#14635b', zorder=3)
            ax.annotate(f'{row.mean:+.3f}', (row.mean, i), xytext=(0,7),
                        textcoords='offset points', ha='center', fontsize=9)
        ax.axvline(0, color='#6f6666', ls='--')
        ax.set(title=title, xlabel='Изменение QLIKE • левее нуля лучше')
        ax.grid(axis='x', alpha=.2)
        ax.set_ylim(-.5, len(rows)-.4)
        ax.set_yticks(range(len(rows)), [f'{SECTOR_NAMES[s]} ({int(n)} дат)' for s,n in rows.dates.items()])
    fig.suptitle('Прогноз риска на 10 сессий по индексам Мосбиржи, 2026 год\n'
                 'Точка — средняя парная разность ошибок, отрезок — 95%-й интервал по блокам из 20 сессий')
    fig.savefig(dest/'sector_contrasts.png', dpi=150, bbox_inches='tight')
    plt.show()
