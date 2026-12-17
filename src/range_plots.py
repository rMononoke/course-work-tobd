"""Графики частоты, последствий и участия акций при отраслевых пробоях."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import SECTOR_NAMES


def plot_range_results(coverage, pairs, effects, dest):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.3), layout='constrained')
    sectors = list(SECTOR_NAMES)
    labels = ['Нефть и газ', 'Финансы', 'Инф.-комм. технологии', 'Потребительский сектор', 'Металлы и добыча']
    rates = coverage.set_index('sector').loc[sectors]
    y = np.arange(len(sectors))
    for col, offset, name, color in [('up', -.17, 'Вверх', '#227b6e'), ('down', .17, 'Вниз', '#b64d64')]:
        bars = axes[0].barh(y + offset, 100 * rates[col] / rates.dates, height=.32, label=name, color=color)
        axes[0].bar_label(bars, labels=rates[col].astype(str), padding=3, fontsize=9)
    axes[0].set(title='Где возникали пробои диапазона', xlabel='Эпизодов на 100 пригодных сессий',
                yticks=y, yticklabels=labels, xlim=(0, 100 * (rates[['up', 'down']].max(axis=1)/rates.dates).max()*1.23))
    axes[0].legend(loc='upper center', bbox_to_anchor=(.5, -.17), ncols=2, frameon=False)
    axes[0].invert_yaxis()

    for ax, field, title, xlabel in zip(
        axes[1:], ['effect10', 'breadth_effect'],
        ['Продолжение движения после пробоя', 'Участие акций в день пробоя'],
        ['Лог-доходность за 10 сессий, разность, п.п.', 'Доля акций с пробоем, разность, п.п.'],
    ):
        result = effects.loc[effects.outcome.eq(field) & effects.block.eq(20)].set_index('sector').loc[sectors]
        ax.hlines(y, result.low, result.high, color='#7a8fa0', lw=2)
        ax.scatter(result['mean'], y, color='#155b64', zorder=3)
        ax.axvline(0, color='#6b6865', ls='--', lw=1)
        ax.set(title=title, xlabel=xlabel, yticks=y,
               yticklabels=[f'{label} · {int(n)} пар' for label, n in zip(labels, result.n)])
        ax.invert_yaxis()
    for ax in axes:
        ax.grid(axis='x', alpha=.23)
    fig.suptitle('Пять отраслей Мосбиржи · 27.11.2023–26.11.2026\n'
                 'Слева числа у столбцов — эпизоды. В центре и справа — разность с контрольными днями, 95%-е интервалы.')
    fig.savefig(dest/'range_sector_results.png', dpi=150)
    plt.show()

    direction = pairs.groupby(['sector', 'direction']).agg(
        n=('date', 'size'), continuation=('event_ret10', lambda x: 100*x.gt(0).mean()),
        observed=('event_share', 'mean'), control=('control_share', 'mean'),
    ).reset_index()
    return direction


def plot_range_example(panel, pairs, stocks, dest):
    # Дата выбирается при известном покрытии бумаг по заранее указанному правилу.
    row = pairs.loc[pairs.date.ge('2026-01-01')].sort_values(
        ['date', 'sector']
    ).iloc[0]
    g = panel.loc[panel.SECID.eq(row.sector)].sort_values('TRADEDATE')
    i = g.TRADEDATE.to_list().index(row.date)
    zoom = g.iloc[max(0, i-35):i+16]
    stock_day = stocks.loc[stocks.TRADEDATE.eq(row.date) & stocks.SECTOR_CODE.eq(row.sector) &
                           stocks.range_ready].copy()
    level = stock_day.range_upper if row.direction == 1 else stock_day.range_lower
    gap = 100 * np.log(stock_day.CLOSE / level) * row.direction
    gap.index = stock_day.ORIGINAL_SECID
    gap = gap.sort_values()
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.7), layout='constrained',
                             gridspec_kw={'width_ratios': [1.12, 1.12, .85]})
    for ax, data, title in zip(axes[:2], [g, zoom], ['Вся история', '35 сессий до и 15 после']):
        ax.plot(data.TRADEDATE, data.CLOSE, color='#234a76', label='Закрытие')
        ax.fill_between(data.TRADEDATE, data.range_lower, data.range_upper, alpha=.19,
                        color='#6797af', label='Границы из прошлых 20 закрытий')
        ax.axvline(row.date, color='#ae673c', lw=1, ls='--')
        ax.scatter(row.date, row.close, color='#ae673c', zorder=4, label='Дата пробоя')
        ax.set(title=title, ylabel='Пункты индекса', xlabel='Дата')
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y' if ax is axes[0] else '%d.%m.%Y'))
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8, loc='best')
    axes[2].barh(gap.index, gap, color=np.where(gap.gt(0), '#227b6e', '#9ba9b2'))
    axes[2].axvline(0, color='#737373', lw=1)
    axes[2].set(title=f'Акции группы · {row.event_hits} из {row.event_available} с пробоем',
                xlabel='Расстояние от своего уровня, %\nДля однонаправленного пробоя значение > 0')
    axes[2].grid(axis='x', alpha=.2)
    fig.suptitle(f'{SECTOR_NAMES[row.sector]} · {row.sector} · пробой {"вверх" if row.direction == 1 else "вниз"} '
                 f'{row.date:%d.%m.%Y}\nПервый сопоставленный эпизод 2026 года')
    fig.savefig(dest/'range_example.png', dpi=150)
    plt.show()
