"""Иллюстрации методов, отраслевых различий и качества прогноза."""

from itertools import combinations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import SECTOR_NAMES
from .volatility_forecast import MODELS
from .volatility_patterns import METHODS

SECTORS = list(SECTOR_NAMES)
SECTOR_LABELS = ['Нефть и газ', 'Финансы', 'Инф.-комм. технологии', 'Потребительский сектор', 'Металлы и добыча']
PALETTE = ['#245c78', '#b85737', '#37836c', '#77518c', '#ad8235']


def save(fig, dest, name):
    fig.savefig(dest / f'{name}.png', dpi=140)
    plt.show()


def show_detectors(panel, dest):
    """По одному рисунку на метод, один и тот же масштаб времени по отраслям."""
    for method, name in METHODS.items():
        fig, axes = plt.subplots(5, 2, figsize=(14, 11), sharex='col', sharey='row', layout='constrained')
        for index, (sector, label) in enumerate(zip(SECTORS, SECTOR_LABELS)):
            full = panel.loc[panel.SECID.eq(sector)]
            for column, period in enumerate([full, full.loc[full.TRADEDATE.ge('2026-01-01')]]):
                ax = axes[index, column]
                ax.plot(period.TRADEDATE, period[method]*100, color=PALETTE[0], lw=1.2, label='Оценка')
                for side, color, title in [('low', PALETTE[2], 'Нижний дециль'),
                                           ('high', PALETTE[1], 'Верхний дециль')]:
                    ax.plot(period.TRADEDATE, period[f'{method}_{side}_threshold']*100,
                            color=color, lw=1, ls='--', label=title)
                low = period.loc[period.common_ready & period[f'{method}_entry']]
                ax.scatter(low.TRADEDATE, low[method]*100, c=PALETTE[2], s=15, label='Вход в затишье')
                if column == 0:
                    ax.set_ylabel(label)
                ax.grid(alpha=.21)
                ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=7))
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
        for ax, title in zip(axes[0], ['Вся история', 'Подробно · 2026 год']):
            ax.set_title(title)
        axes[-1, 0].set_xlabel('Торговая дата')
        axes[-1, 1].set_xlabel('Торговая дата')
        axes[0, 1].legend(loc='upper right', fontsize=8, ncol=2)
        unit = 'Ширина относительно средней цены, %' if method == 'bollinger' else 'Дневная волатильность, %'
        fig.suptitle(f'{name}\n{unit}. Пороги рассчитаны из прошлых 120 сессий.')
        save(fig, dest, f'detector_{method}')


def compare_detectors(panel, counts, effects, dest):
    labels = ['Боллинджер', 'Закрытия', 'Yang–Zhang']
    rates = counts.assign(rate=100*counts.entries/counts.dates).pivot(
        index='sector', columns='method', values='rate'
    ).reindex(index=SECTORS, columns=METHODS)
    pairs = list(combinations(METHODS, 2))
    overlap = []
    for sector in SECTORS:
        g = panel.loc[panel.SECID.eq(sector) & panel.common_ready]
        overlap.append([100*(g[f'{a}_low'] & g[f'{b}_low']).sum() /
                        (g[f'{a}_low'] | g[f'{b}_low']).sum() for a, b in pairs])
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.7), layout='constrained')
    for ax, array, xlabels, max_value, title in [
        (axes[0], rates.to_numpy(), labels, rates.max().max(), 'Входы в затишье на 100 пригодных дат'),
        (axes[1], np.asarray(overlap), ['Полосы и\nзакрытия','Полосы и\nYang–Zhang','Закрытия и\nYang–Zhang'],
         100, 'Совпадение дней затишья, %'),
    ]:
        chart = ax.imshow(array, cmap='Blues', vmin=0, vmax=max_value, aspect='auto')
        ax.set(xticks=range(3), xticklabels=xlabels, yticks=range(5), yticklabels=SECTOR_LABELS, title=title)
        for (i, j), value in np.ndenumerate(array):
            ax.text(j, i, f'{value:.1f}', ha='center', va='center',
                    color='white' if value > .62*max_value else '#172831')
        fig.colorbar(chart, ax=ax, shrink=.78)
    fig.suptitle('Сравнение детекторов · пять отраслей, общие даты\n'
                 'Совпадение = дни с обоими сигналами / дни хотя бы с одним сигналом')
    save(fig, dest, 'detector_comparison')

    primary = effects.query('horizon == 10 and block == 20')
    order = ['ALL', *SECTORS]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True, layout='constrained')
    for ax, outcome, title, xlabel in [
        (axes[0], 'log_ratio', 'Волатильность в следующие 10 сессий', 'Логарифм отношения дисперсий к контролю'),
        (axes[1], 'high_effect', 'Переход к высокой волатильности', 'Разность частот с контролем, п.п.'),
    ]:
        for i, method in enumerate(METHODS):
            group = primary.loc[primary.outcome.eq(outcome) & primary.method.eq(method)].set_index('sector').reindex(order)
            y = np.arange(len(order)) + (i-1)*.23
            ax.hlines(y, group.low, group.high, color=PALETTE[i])
            ax.scatter(group['mean'], y, color=PALETTE[i], label=labels[i], s=24)
            for x, point, n in zip(group.high, y, group.n):
                if pd.notna(n):
                    ax.annotate(f'{int(n)}', (x, point), xytext=(3, 0), textcoords='offset points',
                                va='center', fontsize=7, color=PALETTE[i])
        ax.margins(x=.12)
        ax.axvline(0, color='#7a7a7a', ls='--')
        ax.set(title=title, xlabel=xlabel, yticks=range(len(order)), yticklabels=['Пять отраслей', *SECTOR_LABELS])
        ax.grid(axis='x', alpha=.2)
    axes[0].invert_yaxis()
    axes[1].legend(loc='upper left', bbox_to_anchor=(0, -.16), ncol=3, fontsize=9)
    fig.suptitle('Что происходило после входа в затишье\nТочки — оценка, отрезки — 95%-е интервалы, числа — пары дат')
    save(fig, dest, 'post_compression_comparison')


def plot_persistence(correlations, spells, dest):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout='constrained')
    for sector, label, color in zip(SECTORS, SECTOR_LABELS, PALETTE):
        g = correlations.loc[correlations.sector.eq(sector)]
        axes[0].plot(g.lag, g.absolute, marker='o', label=label, color=color)
    axes[0].axhline(0, color='#777777', ls='--', lw=1)
    axes[0].set(title='Насколько долго сохраняется размах доходностей',
                xlabel='Лаг, торговые сессии', ylabel='Автокорреляция абсолютных доходностей',
                xticks=[1, 2, 5, 10, 20])
    axes[0].legend(fontsize=8, ncol=2)
    median = spells.groupby(['sector', 'method']).sessions.median().unstack().reindex(SECTORS)
    x = np.arange(len(SECTORS))
    for k, (method, label) in enumerate(zip(METHODS, ['Полосы', 'Закрытия', 'Yang–Zhang'])):
        axes[1].bar(x+(k-1)*.24, median[method], .23, color=PALETTE[k], label=label)
    axes[1].set(title='Длительность завершённых периодов высокого риска',
                ylabel='Медиана, торговые сессии', xticks=x, xticklabels=SECTORS)
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle('Кластеризация волатильности на дневных отраслевых индексах\n'
                 'Высокий риск — значение выше исторического верхнего дециля')
    save(fig, dest, 'volatility_persistence')


def plot_stock_patterns(stocks, summary, dest):
    g = summary.set_index('SECTOR_CODE').reindex(SECTORS)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.9), layout='constrained')
    y = np.arange(len(SECTORS))
    left = np.zeros(len(SECTORS))
    for col, color, name in [('opening_only', PALETTE[1], 'Только разрыв'),
                              ('intraday_only', PALETTE[0], 'Только внутри сессии'),
                              ('both', PALETTE[2], 'Оба сигнала')]:
        values = 100*g[col]/g.eligible
        axes[0].barh(y, values, left=left, color=color, label=name)
        left += values.to_numpy()
    axes[0].set(title='Где возникает всплеск волатильности',
                xlabel='Частота на 100 сопоставимых дней акции',
                yticks=y, yticklabels=[f'{sec} · {int(n):,} дней' for sec,n in g.eligible.items()])
    axes[0].legend(fontsize=8, loc='upper left', bbox_to_anchor=(0, -.16), ncol=3)
    percent = 100*g.down_share_spikes
    axes[1].barh(y, percent, color=PALETTE[1], label='Отрицательные доходности')
    axes[1].barh(y, 100-percent, left=percent, color=PALETTE[0], label='Положительные доходности')
    axes[1].axvline(50, color='white', lw=1, ls='--')
    axes[1].set(title='В какую сторону пришлась дисперсия при всплеске',
                xlabel='Средняя доля внутрисессионной дисперсии, %', yticks=y, yticklabels=SECTOR_LABELS)
    axes[1].legend(fontsize=8, loc='upper left', bbox_to_anchor=(0, -.16), ncol=2)
    for ax in axes:
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=.2)
    fig.suptitle('Часовые данные акций · окно 10:00–18:00 МСК\n'
                 'Всплеск — превышение 90-го процентиля собственной прошлой истории')
    save(fig, dest, 'stock_shock_comparison')

    stock = stocks.loc[stocks.SECID.eq('SBER')].sort_values('TRADEDATE')
    fig, axes = plt.subplots(3, 2, figsize=(13, 8), sharex='col', sharey='row', layout='constrained')
    for column, period in enumerate([stock, stock.loc[stock.TRADEDATE.ge('2026-01-01')]]):
        for row, (field, flag, label, color) in enumerate([
            ('opening_var', 'opening_spike', 'Разрыв открытия, %', PALETTE[1]),
            ('intraday_var', 'intraday_spike', 'Колебания 10:00–18:00, %', PALETTE[0]),
        ]):
            ax = axes[row, column]
            ax.plot(period.TRADEDATE, 100*np.sqrt(period[field]), color=color, lw=.9)
            spike = period.loc[period[flag].eq(True)]
            ax.scatter(spike.TRADEDATE, 100*np.sqrt(spike[field]), color=color, s=12, label='Выше своего 90-го процентиля')
            if column == 0:
                ax.set_ylabel(label)
        ax = axes[2, column]
        ax.plot(period.TRADEDATE, 100*period.down_share, color=PALETTE[3], lw=.9)
        ax.axhline(50, color='gray', ls='--', lw=1)
        if column == 0:
            ax.set_ylabel('Доля падений, %')
        axes[0, column].set_title(['Вся история', 'Подробно · 2026 год'][column])
    for ax in axes.flat:
        ax.grid(alpha=.2)
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
    axes[0, 1].legend(fontsize=8)
    fig.suptitle('SBER · разрывы открытия, внутрисессионные колебания и доля падений')
    save(fig, dest, 'stock_volatility_example')


def plot_forecasts(metrics, differences, test, dest):
    fig, ax = plt.subplots(figsize=(12, 4.4), layout='constrained')
    x = np.arange(len(SECTORS))
    for k, (method, title) in enumerate(MODELS.items()):
        g = metrics.loc[metrics.model.eq(method)].set_index('sector').reindex(SECTORS)
        ax.bar(x+(k-2)*.15, g.qlike, .145, label=title, color=PALETTE[k])
    ax.set(title='Ошибки прогнозов будущей дисперсии · 2026 год',
           ylabel='QLIKE · меньше лучше', xticks=x, xticklabels=SECTORS)
    ax.legend(loc='upper left', bbox_to_anchor=(0, -.14), ncol=3, fontsize=9)
    ax.grid(axis='y', alpha=.2)
    save(fig, dest, 'forecast_qlike')

    fig, axes = plt.subplots(2, 3, figsize=(15, 6), sharex=True, sharey=True, layout='constrained')
    for ax, ((new, old), group) in zip(axes.flat, differences.groupby(['new', 'old'], sort=False)):
        g = group.set_index('sector').reindex(['ALL', *SECTORS])
        y = np.arange(len(g))
        ax.hlines(y, g.low, g.high, color='#607d96')
        ax.scatter(g['mean'], y, color=PALETTE[0], s=20)
        ax.axvline(0, color='gray', ls='--', lw=1)
        ax.set(title=f'{MODELS[new]}\nминус {MODELS[old]}',
               yticks=y, yticklabels=['Пять отраслей', *SECTORS])
        ax.grid(axis='x', alpha=.2)
    axes[0, 0].invert_yaxis()
    fig.supxlabel('Парная разность QLIKE · отрицательное значение в пользу первой модели')
    fig.suptitle('Сопоставление прогнозов на одних датах · 95%-е интервалы')
    save(fig, dest, 'forecast_contrasts')

    fig, axes = plt.subplots(3, 2, figsize=(14, 7.7), sharex=True, sharey=True, layout='constrained')
    g = test.loc[test.SECID.eq('MOEXFN')].sort_values('TRADEDATE')
    for ax, (method, title), color in zip(axes.flat, MODELS.items(), PALETTE):
        ax.plot(g.TRADEDATE, 100*np.sqrt(g.future_var10), lw=.95, color='#657785', label='Известный позднее исход')
        ax.plot(g.TRADEDATE, 100*np.sqrt(g[method]), color=color, lw=1.2, label='Прогноз')
        ax.set_title(title)
        ax.grid(alpha=.19)
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=7))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
    axes[0, 0].legend(fontsize=8)
    axes[-1, -1].axis('off')
    fig.supylabel('Дневная волатильность, %')
    fig.supxlabel('Дата прогноза')
    fig.suptitle('MOEXFN · прогноз на 10 сессий отдельно по каждому методу')
    save(fig, dest, 'forecast_by_method')
