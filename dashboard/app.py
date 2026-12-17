"""Интерактивное исследование волатильных паттернов Мосбиржи."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import SECTOR_NAMES
from src.research_models import loss
from src.volatility_forecast import MODELS
from src.volatility_patterns import METHODS

from src.trend_study import signals, REG
MODELS = {**MODELS, "trend":"Бустинг · тренд и углы"}
INDEX_NAMES = {**SECTOR_NAMES, 'MOEXIT': 'Информационно-коммуникационные технологии'}
D = ROOT/'data/results_2_4/sector_indices'
V = D/'volatility_study'
B = ROOT/'data/results_2_5'
COLORS = ['#245c78', '#b85737', '#37836c', '#77518c', '#ad8235','#bd4879']
METHOD_COLORS = dict(zip(METHODS.values(), COLORS))
MODEL_COLORS = dict(zip(MODELS.values(), COLORS))
METHOD_OPTIONS = {label: key for key, label in METHODS.items()}
OUTCOME_OPTIONS = {'Отношение дисперсий к контролю': 'log_ratio',
                   'Переход к высокому риску': 'high_effect'}

st.set_page_config(page_title='Паттерны Мосбиржи', layout='wide')
st.markdown("""<style>
.block-container {max-width: 1440px; padding-top: 2rem;}
</style>""", unsafe_allow_html=True)


@st.cache_data(show_spinner='Загрузка результатов 2.4')
def load_data():
    parquet = {
        'panel': V/'index_daily.parquet', 'events': V/'matched_compressions.parquet',
        'hourly': V/'stock_intraday.parquet', 'preds': V/'forecast/predictions.parquet',
        'stocks': D/'range_study/eligible_stock_days.parquet',
        'break_pairs': D/'range_study/matched_breakouts.parquet',
        'states': D/'joint_states.parquet',
    }
    tables = {name: pd.read_parquet(path) for name, path in parquet.items()}
    for name, path in {
        'effects': V/'effects.csv', 'trend': D/'range_study/effects.csv',
        'model_comp': V/'forecast/contrasts.csv',
        'correlations': V/'return_persistence.csv', 'spells': V/'high_volatility_spells.csv',
    }.items():
        tables[name] = pd.read_csv(path)
    tables['preds'] = tables['preds'].query("fold == '2026-01'").copy()
    keys = ['SECID','TRADEDATE']
    extra = pd.read_parquet(V/'trends/predictions.parquet')
    tables['preds'] = tables['preds'].merge(extra[keys+['trend']],on=keys,how='left',validate='1:1')
    if tables['preds'].trend.isna().any():
        raise ValueError('Не все прогнозы имеют пару.')
    compare = pd.read_csv(V/'trends/comparison.csv').rename(columns={'Индекс':'sector','q':'q_BY'})
    tables['model_comp'] = pd.concat([compare.assign(new='trend',old='bands'),tables['model_comp']])
    tables['cross'] = pd.read_parquet(V/'trends/events.parquet')
    tables['daily'] = pd.concat([signals(g) for _,g in tables['panel'].groupby('SECID')])
    return tables


def chart(fig, xlabel=None, ylabel=None, height=None):
    fig.update_layout(
        template='plotly_white', margin=dict(l=12, r=18, t=76, b=24),
        font=dict(family='Arial', size=13), height=height or 410,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0),
    )
    if xlabel:
        fig.update_xaxes(title_text=xlabel)
    if ylabel:
        fig.update_yaxes(title_text=ylabel)
    st.plotly_chart(fig, width='stretch')


def effect_chart(frame, title, xlabel, group):
    fig = go.Figure()
    for label, rows in frame.groupby(group, sort=False):
        fig.add_trace(go.Scatter(
            x=rows['mean'], y=rows.sector.map(INDEX_NAMES), name=label, mode='markers',
            marker=dict(size=10, color=METHOD_COLORS.get(label, '#245c78')),
            error_x=dict(type='data', array=rows.high-rows['mean'], arrayminus=rows['mean']-rows.low,
                         symmetric=False),
            customdata=rows[['n','q_BY']].to_numpy(),
            hovertemplate='%{y}<br>Оценка %{x:.3f}<br>Пар %{customdata[0]}<br>q BY %{customdata[1]:.3f}<extra>%{fullData.name}</extra>',
        ))
    fig.add_vline(x=0, line_dash='dash', line_color='#748080')
    fig.update_layout(title=title)
    chart(fig, xlabel=xlabel)


try:
    tables = load_data()
except (FileNotFoundError, ValueError) as err:
    st.error(f'Для дашборда нужны актуальные результаты. Выполните ноутбук 2.4. {err}')
    st.stop()

panel = tables['panel']
with st.sidebar:
    st.header('Фильтры')
    date_range = st.date_input(
        'Период данных', value=(panel.TRADEDATE.min().date(), panel.TRADEDATE.max().date()),
        min_value=panel.TRADEDATE.min().date(), max_value=panel.TRADEDATE.max().date(), format='DD.MM.YYYY',
    )
    choices = st.multiselect('Отрасли', list(INDEX_NAMES), default=list(INDEX_NAMES),
                             format_func=lambda code: f'{INDEX_NAMES[code]} · {code}', key='sectors')
    st.caption('Даты меняют описательные графики. Интервалы показывают расчёт на полной выборке и сохраняют исходную поправку на множественные проверки.')

if len(date_range) != 2:
    st.info('Выберите начало и конец периода.')
    st.stop()
if not choices:
    st.info('Выберите хотя бы одну отрасль.')
    st.stop()

start, end = map(pd.Timestamp, date_range)
selected = panel.loc[panel.SECID.isin(choices) & panel.TRADEDATE.between(start, end)].copy()
if selected.empty:
    st.warning('В выбранном периоде нет наблюдений.')
    st.stop()

st.title('Тренды и волатильность отраслей Мосбиржи')
st.write('Сравните, как методы определяют затишье, где возникают всплески и какие акции движутся вместе с отраслевым индексом.')
st.caption('Дневные данные индексов и часовые свечи акций из обновлённого задания 2.4.')
c1, c2, c3 = st.columns(3)
c1.metric('Выбрано отраслей', len(choices))
c2.metric('Торговых дат', selected.TRADEDATE.nunique())
c3.metric('Общих дат трёх детекторов', selected.loc[selected.common_ready, 'TRADEDATE'].nunique())
tabs = st.tabs(['Динамика и детекторы', 'После затишья', 'Часовые всплески', 'Пробои и акции',
               'Прогноз волатильности', 'Устойчивость и время', 'Тренды', 'Углы и выходы'])

with tabs[0]:
    st.subheader('Как различались динамика индексов и сигналы затишья')
    v = selected.sort_values('TRADEDATE').copy()
    v['Отрасль'] = v.SECID.map(INDEX_NAMES)
    v['Индекс'] = 100*v.CLOSE/v.groupby('SECID').CLOSE.transform('first')
    fig = px.line(v, x='TRADEDATE', y='Индекс', color='Отрасль', custom_data=['SECID', 'CLOSE'],
                  title='Динамика индексов на общей шкале')
    fig.update_traces(hovertemplate='%{customdata[0]} · %{x|%d.%m.%Y}<br>Закрытие %{customdata[1]:.1f} п.<br>Индекс %{y:.1f}<extra></extra>')
    fig.add_hline(y=100, line_dash='dash', line_color='#a0a9ad')
    chart(fig, 'Дата', 'Начало выбранного периода = 100')

    method_label = st.selectbox('Детектор для подробного просмотра', list(METHOD_OPTIONS), key='detector')
    method = METHOD_OPTIONS[method_label]
    sector = st.selectbox('Индекс для подробного просмотра', choices, key='detector_sector')
    series = selected.loc[selected.SECID.eq(sector)].sort_values('TRADEDATE')
    fig = go.Figure()
    for column, label, color, dash in [(method,'Оценка',COLORS[0],'solid'),
                                        (f'{method}_low_threshold','Нижний дециль',COLORS[2],'dash'),
                                        (f'{method}_high_threshold','Верхний дециль',COLORS[1],'dash')]:
        fig.add_trace(go.Scatter(x=series.TRADEDATE, y=100*series[column], name=label, line=dict(color=color, dash=dash)))
    events = series.loc[series[f'{method}_entry'] & series.common_ready]
    fig.add_trace(go.Scatter(x=events.TRADEDATE, y=100*events[method], name='Вход в затишье',
                             mode='markers', marker=dict(color=COLORS[2], size=7)))
    fig.update_layout(title=f'{sector} · {method_label}')
    chart(fig, 'Дата', 'Ширина к средней цене, %' if method == 'bollinger' else 'Дневная волатильность, %')
    st.caption('Децили рассчитаны по прошлым 120 сессиям. Маркеры показаны на датах, общих для всех детекторов.')

    comparable = selected.loc[selected.common_ready]
    if comparable.empty:
        st.info('В выбранном периоде нет дат, пригодных для сравнения всех детекторов.')
    else:
        grouped = comparable.groupby('SECID')
        frequency = grouped[[f'{m}_low' for m in METHODS]].mean().astype(float)*100
        frequency.columns = list(METHODS.values())
        frequency = frequency.rename_axis('Индекс').reset_index().melt(
            id_vars='Индекс', var_name='Метод', value_name='Дней затишья на 100 сессий')
        frequency['Торговых дат'] = frequency['Индекс'].map(grouped.size())
        chart(px.bar(frequency, x='Индекс', y='Дней затишья на 100 сессий', color='Метод',
                     barmode='group', hover_data=['Торговых дат'], color_discrete_map=METHOD_COLORS,
                     title='Частота затишья на общих датах'))
        scores = {}
        for a, b in combinations(METHODS, 2):
            left, right = comparable[f'{a}_low'], comparable[f'{b}_low']
            union = (left | right).groupby(comparable.SECID).sum()
            scores[f'{METHODS[a]} / {METHODS[b]}'] = (
                100*(left & right).groupby(comparable.SECID).sum()/union.where(union.gt(0))
            )
        overlap = pd.DataFrame(scores).astype(float).round(1)
        fig = px.imshow(overlap, text_auto='.1f', zmin=0, zmax=100, color_continuous_scale='Blues',
                        aspect='auto', labels={'x':'Пара методов','y':'Индекс','color':'Доля, %'},
                        title='Совпадение дат затишья между методами')
        fig.update_xaxes(tickangle=15)
        chart(fig)
        st.caption('В знаменателе даты, когда хотя бы один из двух методов показал затишье.')

with tabs[1]:
    st.subheader('Что происходило после затишья')
    outcome_label = st.selectbox('Показатель результата', list(OUTCOME_OPTIONS))
    outcome = OUTCOME_OPTIONS[outcome_label]
    horizon = st.selectbox('Горизонт, торговых сессий', [5, 10, 20], index=1)
    block = max(20, 2*horizon)
    effects = tables['effects']
    primary = effects.loc[effects.sector.isin(choices) & effects.outcome.eq(outcome) &
                          effects.horizon.eq(horizon) & effects.block.eq(block)].copy()
    primary['Метод'] = primary.method.map(METHODS)
    effect_chart(primary, f'Эффект относительно контрольных дней · {horizon} сессий, вся история',
                 'Логарифм отношения дисперсий' if outcome == 'log_ratio' else 'Разность частот, п.п.', 'Метод')
    st.caption('Точка — оценка, отрезок — 95%-й интервал. Основной горизонт — 10 сессий. q указан для основных оценок.')
    events = tables['events']
    visible = events.loc[events.sector.isin(choices) & events.date.between(start, end)].copy()
    if visible.empty:
        st.info('В выбранном периоде нет сопоставленных эпизодов затишья.')
    else:
        visible['Метод'] = visible.method.map(METHODS)
        field = f'{outcome}{horizon}'
        fig = px.strip(visible, x='sector', y=field, color='Метод', stripmode='overlay',
                       color_discrete_map=METHOD_COLORS,
                       hover_data={'date':'|%d.%m.%Y','control_date':'|%d.%m.%Y','distance':':.2f'},
                       labels={'sector':'Индекс',field:'Разность относительно контроля'},
                       title=f'Отдельные пары событий в выбранный период · {len(visible)}')
        fig.add_hline(y=0, line_dash='dash', line_color='#748080')
        chart(fig)

with tabs[2]:
    st.subheader('Разрывы открытия и внутрисессионные всплески')
    h = tables['hourly']
    window = h.loc[h.SECTOR_CODE.isin(choices) & h.TRADEDATE.between(start, end)]
    summary = window.dropna(subset=['opening_spike','intraday_spike']).copy()
    if summary.empty:
        st.info('В выбранном периоде нет дней с пригодной историей для обеих мер всплесков.')
    else:
        summary['Только открытие'] = summary.opening_spike & ~summary.intraday_spike
        summary['Только внутри дня'] = summary.intraday_spike & ~summary.opening_spike
        summary['Оба сигнала'] = summary.opening_spike & summary.intraday_spike
        kinds = ['Только открытие', 'Только внутри дня', 'Оба сигнала']
        daily = summary.groupby('SECTOR_CODE')
        frequencies = (100*daily[kinds].mean()).astype(float).reset_index().melt(
            id_vars='SECTOR_CODE', var_name='Тип', value_name='Частота')
        frequencies['Дней акций'] = frequencies.SECTOR_CODE.map(daily.size())
        chart(px.bar(frequencies, x='SECTOR_CODE', y='Частота', color='Тип', hover_data=['Дней акций'],
                     color_discrete_sequence=COLORS, title='Типы всплесков по отраслям'),
              'Группа акций', 'На 100 пригодных дней акции')
        downside = summary.loc[summary.intraday_spike].groupby('SECTOR_CODE').down_share.agg(['mean','count'])
        if not downside.empty:
            downside = downside.reset_index()
            downside['Доля падений, %'] = downside['mean']*100
            fig = px.bar(downside, x='SECTOR_CODE', y='Доля падений, %', hover_data={'count':True},
                         title='Какая доля внутрисессионной дисперсии пришлась на падения')
            fig.add_hline(y=50, line_dash='dash', line_color='#748080')
            fig.update_yaxes(range=[0, 100])
            chart(fig, 'Группа акций')
    available = sorted(window.loc[window.eligible, 'SECID'].unique())
    if available:
        stock = st.selectbox('Акция для графика часовой волатильности', available,
                             index=available.index('SBER') if 'SBER' in available else 0)
        g = window.loc[window.SECID.eq(stock)].sort_values('TRADEDATE')
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.1)
        for field, flag, label, color in [('opening_var','opening_spike','Разрыв открытия',COLORS[1]),
                                          ('intraday_var','intraday_spike','Колебания 10:00–18:00',COLORS[0])]:
            fig.add_trace(go.Scatter(x=g.TRADEDATE, y=100*np.sqrt(g[field]), name=label, line=dict(color=color)), row=1,col=1)
            spikes = g.loc[g[flag].eq(True)]
            fig.add_trace(go.Scatter(x=spikes.TRADEDATE, y=100*np.sqrt(spikes[field]), name=f'Всплеск · {label}',
                                     mode='markers', marker=dict(color=color, size=6)), row=1,col=1)
        fig.add_trace(go.Scatter(x=g.TRADEDATE, y=100*g.down_share, name='Доля падений',
                                 line=dict(color=COLORS[3])), row=2,col=1)
        fig.add_hline(y=50, line_dash='dash', line_color='#748080', row=2,col=1)
        fig.update_yaxes(title_text='Корень дисперсии, %', row=1,col=1)
        fig.update_yaxes(title_text='Доля падений, %', range=[0,100], row=2,col=1)
        fig.update_layout(title=f'{stock} · дневные оценки по часовым свечам')
        chart(fig, height=570)
    st.caption('Для внутрисессионной оценки нужны восемь полных баров с 10:00 до 18:00 МСК. Всплеск — превышение собственного исторического верхнего дециля.')

break_pairs, trend, stocks = tables['break_pairs'], tables['trend'], tables['stocks']

with tabs[3]:
    st.subheader('Продолжение тренда и участие акций')
    st.caption('Сигнал возникает после закрытия за максимумом или минимумом предыдущих 20 закрытий. Точки показывают разность с более ранними сопоставимыми датами. Интервалы рассчитаны по всем датам выбранных отраслей.')
    for outcome, label in [('effect10', 'Движение в сторону пробоя за 10 сессий, п.п.'),
                           ('breadth_effect', 'Доля акций с однонаправленным пробоем, п.п.')]:
        group = trend.loc[trend.outcome.eq(outcome) & trend.block.eq(20) & trend.sector.isin(choices)]
        fig = go.Figure(go.Scatter(
            x=group['mean'], y=group.sector.map(INDEX_NAMES), mode='markers',
            error_x=dict(type='data', array=group.high-group['mean'], arrayminus=group['mean']-group.low, symmetric=False),
            customdata=group[['n','q_BY']].to_numpy(),
            hovertemplate='%{y}<br>Разность: %{x:.2f} п.п.<br>Пар: %{customdata[0]}<br>q BY: %{customdata[1]:.3f}<extra></extra>',
        ))
        fig.add_vline(x=0, line_dash='dash', line_color='#9caeb3')
        fig.update_layout(xaxis_title=label)
        chart(fig, height=330)
    view = break_pairs.loc[break_pairs.sector.isin(choices) & break_pairs.date.between(start, end)]
    if view.empty:
        st.info('В выбранном периоде нет сопоставленных пробоев диапазона.')
    else:
        tags = {f'{r.sector} · {r.date:%d.%m.%Y} · {"вверх" if r.direction == 1 else "вниз"}': i
                for i, r in view.sort_values('date', ascending=False).iterrows()}
        selected_episode = st.selectbox('Эпизод для просмотра', list(tags))
        row = view.loc[tags[selected_episode]]
        history = panel.loc[panel.SECID.eq(row.sector)].sort_values('TRADEDATE')
        i = history.TRADEDATE.to_list().index(row.date)
        history = history.iloc[max(0, i-35):i+16]
        fig = go.Figure()
        for col, label in [('CLOSE', 'Закрытие'), ('range_upper', 'Прошлый максимум'),
                           ('range_lower', 'Прошлый минимум')]:
            fig.add_trace(go.Scatter(x=history.TRADEDATE, y=history[col], name=label))
        fig.add_trace(go.Scatter(x=[row.date], y=[row.close], mode='markers', name='Пробой', marker=dict(size=10)))
        chart(fig, 'Дата', 'Пункты индекса')
        day = stocks.loc[stocks.TRADEDATE.eq(row.date) & stocks.SECTOR_CODE.eq(row.sector)].copy()
        hit = 'range_up' if row.direction == 1 else 'range_down'
        st.write(f'В выбранной группе {int(row.event_hits)} из {int(row.event_available)} доступных акций '
                 f'пробили собственный диапазон в том же направлении. На контрольной дате '
                 f'{row.control_date:%d.%m.%Y} — {int(row.control_hits)} из {int(row.control_available)}.')
        st.dataframe(day[['ORIGINAL_SECID', 'CLOSE', hit]].sort_values(hit, ascending=False).rename(
            columns={'ORIGINAL_SECID':'Тикер на дату', 'CLOSE':'Закрытие, руб.', hit:'Пробой в ту же сторону'}),
            hide_index=True)


with tabs[4]:
    st.subheader('Прогноз дисперсии на следующие 10 сессий')
    st.caption('У всех моделей одни и те же даты и индексы. Меньшая QLIKE соответствует меньшей ошибке. Проверка 2026 года ретроспективная.')
    preds = tables['preds']
    view = preds.loc[preds.SECID.isin(choices) & preds.TRADEDATE.between(start, end)]
    if view.empty:
        st.info('Нет прогнозов за выбранный период. Проверочная панель относится к 2026 году.')
    else:
        errors = pd.DataFrame({MODELS[m]: loss(view.future_var10, view[m]) for m in MODELS})
        performance = errors.groupby(view.SECID).mean().reset_index().melt(
            id_vars='SECID', var_name='Модель', value_name='QLIKE')
        performance['Дат'] = performance.SECID.map(view.groupby('SECID').size())
        chart(px.bar(performance, x='SECID', y='QLIKE', color='Модель', barmode='group',
                     color_discrete_map=MODEL_COLORS, hover_data=['Дат'],
                     title='Ошибка шести моделей за выбранный период'), 'Индекс')
        index = st.selectbox('Индекс для графика прогнозов', sorted(view.SECID.unique()))
        available_models = st.multiselect('Линии прогноза', list(MODELS.values()),
                                          default=[MODELS['bands'], MODELS['trend'], MODELS['ohlc']], key='forecast_models')
        g = view.loc[view.SECID.eq(index)].sort_values('TRADEDATE')
        fig = go.Figure()
        for field,label,color in [('future_var10','Известный позднее исход','#647581'),
                                  *((m,label,MODEL_COLORS[label]) for m,label in MODELS.items() if label in available_models)]:
            fig.add_trace(go.Scatter(x=g.TRADEDATE,y=100*np.sqrt(g[field]), name=label,
                                     line=dict(color=color, width=1.6)))
        fig.update_layout(title=f'{index} · прогнозы и последующее наблюдение')
        chart(fig, 'Дата прогноза', 'Корень дисперсии, % за день')
    comp = tables['model_comp']
    options = {f'{MODELS[a]} − {MODELS[b]}': (a, b) for a,b in comp[['new','old']].drop_duplicates().itertuples(index=False)}
    pair = st.selectbox('Разность QLIKE на полной проверочной панели', list(options))
    new, old = options[pair]
    subset = comp.loc[comp.sector.isin(choices) & comp.new.eq(new) & comp.old.eq(old)].copy()
    subset['Сравнение'] = pair
    effect_chart(subset, 'Парные разности QLIKE · вся проверочная панель 2026', 'Разность QLIKE', 'Сравнение')
    st.caption('Разность отрицательна, если первая модель ошибалась меньше второй. Фильтр дат действует на прогнозы и столбцы ошибок.')

with tabs[5]:
    st.subheader('Устойчивость колебаний и стоимость расчётов')
    corr = tables['correlations'].loc[lambda t: t.sector.isin(choices)]
    fig = px.line(corr, x='lag', y='absolute', color='sector', markers=True,
                  title='Автокорреляция абсолютных доходностей · вся история')
    fig.add_hline(y=0, line_dash='dash', line_color='#748080')
    chart(fig, 'Лаг, сессии', 'Автокорреляция')
    spells = tables['spells'].loc[lambda t: t.sector.isin(choices)].copy()
    spells['Метод'] = spells.method.map(METHODS)
    chart(px.box(spells, x='sector', y='sessions', color='Метод', color_discrete_map=METHOD_COLORS,
                 title='Завершённые эпизоды высокого риска · вся история'), 'Индекс', 'Длительность, сессии')
    with st.expander('Совместные состояния K-means'):
        states = tables['states'].query("fold == '2026-01'")
        states = states.loc[states.TRADEDATE.between(start,end)]
        if states.empty:
            st.info('Нет состояний модели на выбранных датах.')
        else:
            fields = [f'{code}_bw_percentile' for code in choices]
            state_summary = 100*states.groupby('state')[fields].mean()
            state_summary.columns = choices
            chart(px.imshow(state_summary.round(1), zmin=0, zmax=100, text_auto=True, aspect='auto',
                            labels={'x':'Индекс','y':'Группа','color':'Процентиль'},
                            title='Ширина полос в совместных состояниях'), height=320)

    measured = B/'notebook_run_status.json'
    if measured.is_file():
        bench = pd.read_json(measured, dtype={'stage':str}).query("status == 'ok'")
        if not bench.empty:
            chart(px.bar(bench, x='stage', y='wall_seconds', text_auto='.2f',
                         title='Полное выполнение ноутбуков на локальных снимках',
                         hover_data=['cells','started_utc']), 'Ноутбук', 'Секунды')
            st.caption('Включены запуск ядра, вычисления и построение графиков. Сетевой эксперимент и чтение Parquet показаны в ноутбуке 2.5.')

daily = tables['daily']
days = daily[daily.SECID.isin(choices) & daily.TRADEDATE.between(start,end)]
with tabs[6]:
    st.subheader('Как долго сохранялось направление рынка?')
    st.caption('Режим определён до начала сессии. ADX измеряет силу движения. Для роста или снижения нужны ADX ≥ 25 и согласие направления DI, средних за 20 и 50 дней и наклона SMA20. ADX < 20 означает флэт. Остальные оценки смешанные.')
    valid = days.dropna(subset=['regime'])
    if valid.empty:
        st.info('Недостаточно предыстории для разметки тренда.')
    else:
        colors = dict(zip(REG,['#14785e','#c24a46','#386eb1','#ab9b88']))
        freq = pd.crosstab(valid.SECID,valid.regime).reindex(columns=REG,fill_value=0)
        pct = freq.div(freq.sum(axis=1),axis=0)*100
        fig = go.Figure()
        for name in REG:
            fig.add_bar(y=pct.index,x=pct[name],name=name,orientation='h',marker_color=colors[name],
                        customdata=freq[name],hovertemplate='%{y} · %{x:.1f}% · %{customdata} сессий')
        fig.update_layout(barmode='stack',title='Доля режимов среди размеченных сессий')
        chart(fig,'Доля, %','Индекс')
        code=st.selectbox('Индекс для анализа тренда',sorted(valid.SECID.unique()))
        g=days[days.SECID.eq(code)].sort_values('TRADEDATE')
        fig=go.Figure()
        for col,label in [('bb_mid','SMA20'),('sma50','SMA50')]:
            fig.add_scatter(x=g.TRADEDATE,y=g[col],name=label,mode='lines')
        for name,a in g.groupby('regime'):
            fig.add_scatter(x=a.TRADEDATE,y=a.CLOSE,name=name,mode='markers',
                            marker=dict(size=6,color=colors[name]))
        fig.update_layout(title=f'{code} · цвет точки показывает режим до закрытия')
        chart(fig,'Сессия','Индекс, пункты')
        t=pd.crosstab(g.regime,g.regime.shift(-1),normalize='index')*100
        if not t.empty:
            chart(px.imshow(t.round(1),text_auto=True,zmin=0,zmax=100,aspect='auto',
                            labels=dict(color='Доля, %'),title=f'{code} · переходы на следующую сессию'),
                  'Следующий режим','Исходный режим')
        else:
            st.info('Для переходов нужны соседние размеченные даты.')

with tabs[7]:
    st.subheader('Что происходило после выхода за полосу Боллинджера?')
    st.caption('Период ограничивает даты выхода. Предыстория и исходы могут выходить за выбранные границы. Включены события с полным горизонтом 20 сессий. Плюс означает движение в направлении выхода.')
    e=tables['cross']
    e=e[e.SECID.isin(choices)&e.TRADEDATE.between(start,end)]
    a,b,c=st.columns(3)
    r=a.selectbox('Тренд до выхода',['Все']+REG,key='regime_filter')
    side=b.selectbox('Направление выхода',['Оба','Вверх','Вниз'])
    h=c.selectbox('Сессий после выхода',[5,10,20],index=1)
    if r!='Все':
        e=e[e.regime.eq(r)]
    if side!='Оба':
        e=e[e.direction.eq(side)]
    if e.empty:
        st.info('Нет выходов при выбранных условиях.')
    else:
        y=f'r{h}'
        a,b,c=st.columns(3)
        a.metric('Выходов',len(e))
        b.metric('Вернулись за 5 сессий',f'{e.back.mean():.1%}')
        c.metric('Средняя направленная доходность',f'{e[y].mean():+.2f}%')
        fig=px.scatter(e,x='angle',y=y,color='SECID',symbol='direction',
                       hover_data=['TRADEDATE','regime','strength','share'],
                       labels={'SECID':'Индекс','direction':'Выход','TRADEDATE':'Дата','regime':'Режим',
                               'strength':'Глубина, ATR','share':'Участие, %','angle':'Угол, °',y:'Доходность, %'},
                       title='Одна точка — один выход индекса')
        fig.add_hline(y=0,line_dash='dot')
        chart(fig,'Нормированный угол, °','Направленная лог-доходность, %')
        stats=e.groupby(['SECID','degrees'],observed=True)[y].agg(['size','mean']).reset_index()
        chart(px.bar(stats,x='SECID',y='mean',color='degrees',barmode='group',hover_data=['size'],
                     labels={'degrees':'Угол','size':'Выходов','mean':'Среднее, %','SECID':'Индекс'},
                     title='Среднее по углам · число наблюдений при наведении'),'Индекс','Доходность, %')
        st.caption('Малые группы ненадёжны. Возврат в канал возможен при расширении самих полос. Эти графики описывают выборку и не проверяют значимость.')
        e=e.sort_values(['TRADEDATE','SECID']).reset_index(drop=True)
        tags=[f'{z.SECID} · {z.TRADEDATE:%d.%m.%Y} · {z.direction} · {z.angle:.1f}°' for z in e.itertuples()]
        preferred=next((i for i,t in enumerate(tags) if t.startswith('MOEXMM · 12.01.2026')),0)
        tag=st.selectbox('Эпизод для сравнения масштабов',tags,index=preferred,key='angle_event')
        row=e.iloc[tags.index(tag)]
        g=daily[daily.SECID.eq(row.SECID)].sort_values('TRADEDATE').reset_index(drop=True)
        i=g.index[g.TRADEDATE.eq(row.TRADEDATE)][0]
        g=g.iloc[i-6:i+7]
        z='bb_upper' if row.side==1 else 'bb_lower'
        lo,hi=g[['CLOSE',z]].min().min(),g[['CLOSE',z]].max().max()
        fig=make_subplots(rows=1,cols=2,subplot_titles=['Крупный масштаб','Диапазон оси Y втрое шире'])
        for col,k in [(1,.6),(2,1.8)]:
            for field,label,color in [('CLOSE','Закрытие','#154e77'),(z,'Пересечённая граница','#c25824')]:
                fig.add_trace(go.Scatter(x=g.index-i,y=g[field],name=label,legendgroup=field,
                    showlegend=col==1,line_color=color,mode='lines+markers',text=g.TRADEDATE.dt.strftime('%d.%m.%Y'),
                    hovertemplate='%{text} · %{y:.2f}'),row=1,col=col)
            fig.add_vrect(x0=-1,x1=0,fillcolor='#4187ac',opacity=.15,line_width=0,row=1,col=col)
            fig.update_yaxes(range=[(lo+hi)/2-k*(hi-lo),(lo+hi)/2+k*(hi-lo)],row=1,col=col)
        chart(fig,'Сессии от выхода','Пункты индекса',440)
        st.write(f'На обеих панелях угол равен {row.angle:.1f}°, глубина выхода — {row.strength:.2f} ATR. '
                 'Выделен шаг от предыдущего закрытия к сигналу. В расчёте одна сессия по горизонтали соответствует одному предыдущему ATR по вертикали. Учитывается наклон самой границы.')
        st.caption('ATR — сглаженный истинный диапазон за 14 сессий. Изменение масштаба влияет только на видимый угол.')
