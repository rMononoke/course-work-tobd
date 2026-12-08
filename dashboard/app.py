"""Интерактивное исследование отраслевых паттернов MOEX (этап 2.6)."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.config import SECTOR_NAMES

D=ROOT/'data/results_2_4/sector_indices'
B=ROOT/'data/results_2_5'
COLORS={'MOEXOG':'#2b7286','MOEXFN':'#b8763b','MOEXIT':'#8151a0','MOEXCN':'#619c73','MOEXMM':'#bd5265'}
st.set_page_config(page_title='Отрасли MOEX | Исследование',page_icon='📈',layout='wide')
st.markdown('''<style>
.block-container {max-width: 1500px; padding-top: 2rem;}
.main-title {font-size: 2.1rem; font-weight: 720; line-height: 1.15; letter-spacing: -.03em;}
.kicker {font-size: .76rem; letter-spacing: .12em; font-weight: 700; color:#2b7286; text-transform:uppercase;}
.caption-box {background:#f2f6f7; border-left:3px solid #2b7286; padding:.8rem 1rem; border-radius:.2rem; color:#263b42;}
</style>''',unsafe_allow_html=True)

@st.cache_data(show_spinner='Загружаем результаты исследования…')
def load_data():
    p=pd.read_parquet(D/'sector_daily.parquet'); p.TRADEDATE=pd.to_datetime(p.TRADEDATE)
    e=pd.read_csv(D/'squeeze_events.csv',parse_dates=['date','control_date'])
    effects=pd.read_csv(D/'squeeze_inference.csv')
    preds=pd.read_parquet(D/'predictions.parquet'); preds.TRADEDATE=pd.to_datetime(preds.TRADEDATE)
    states=pd.read_parquet(D/'joint_states.parquet'); states.TRADEDATE=pd.to_datetime(states.TRADEDATE)
    stocks=pd.read_parquet(D/'event_stocks.parquet'); stocks.TRADEDATE=pd.to_datetime(stocks.TRADEDATE)
    comp=pd.read_csv(D/'model_comparisons.csv')
    return p,e,effects,preds,states,stocks,comp

try:
    panel,events,effects,preds,states,stocks,model_comp=load_data()
except (FileNotFoundError,ValueError) as err:
    st.error(f'Не удалось загрузить результаты 2.4: {err}. Сначала выполните ноутбук 2.4 из корня проекта.')
    st.stop()

with st.sidebar:
    st.markdown('### Параметры исследования')
    st.caption('Фильтры применяются к графикам, где это указано. Статистические интервалы рассчитаны заранее на всей доступной выборке.')
    date_range=st.date_input('Период данных',value=(panel.TRADEDATE.min().date(),panel.TRADEDATE.max().date()),
        min_value=panel.TRADEDATE.min().date(),max_value=panel.TRADEDATE.max().date(),format='DD.MM.YYYY')
    choices=st.multiselect('Отрасли',options=list(SECTOR_NAMES),default=list(SECTOR_NAMES),format_func=lambda x:f'{SECTOR_NAMES[x]} · {x}')
    st.divider()
    st.caption('Источник: локальный снимок MOEX и результаты задания 2.4. Данные завершаются 26.11.2026.')
    st.caption('Состояния и прогнозы — исследовательские оценки, не торговые рекомендации.')
if len(date_range)!=2:
    st.info('Выберите начало и конец периода.'); st.stop()
if not choices:
    st.info('Выберите хотя бы одну отрасль.'); st.stop()
start,end=map(pd.Timestamp,date_range)
selected=panel[panel.SECID.isin(choices)&panel.TRADEDATE.between(start,end)].copy()
if selected.empty:
    st.warning('В выбранном периоде нет наблюдений.'); st.stop()

def decorate(fig,ylabel=None):
    fig.update_layout(template='plotly_white',margin=dict(l=12,r=20,t=55,b=20),
        legend=dict(orientation='h',yanchor='bottom',y=1.02,x=0),hovermode='x unified',
        font=dict(family='Arial',size=13),height=fig.layout.height or 450)
    if ylabel: fig.update_yaxes(title_text=ylabel)
    return fig

def chart(fig): st.plotly_chart(fig,width="stretch")

st.markdown('<div class="kicker">Курсовой проект · этап 2.6</div><div class="main-title">Паттерны и риск отраслей MOEX</div>',unsafe_allow_html=True)
st.caption('Пять отраслевых индексов · дневные данные · сигналы после закрытия торгов')
c1,c2,c3,c4=st.columns(4)
c1.metric('Выбрано отраслей',len(choices))
c2.metric('Торговых дат',selected.TRADEDATE.nunique())
c3.metric('Начало периода',f'{selected.TRADEDATE.min():%d.%m.%Y}')
c4.metric('Конец периода',f'{selected.TRADEDATE.max():%d.%m.%Y}')
st.markdown('<div class="caption-box"><b>Исследовательский вопрос:</b> отличается ли изменение риска после сжатия полос Боллинджера от сопоставимых прошлых дней и различается ли эта связь между отраслями?</div>',unsafe_allow_html=True)
tabs=st.tabs(['01  Динамика','02  Полосы и сигналы','03  Сжатие и риск','04  Прогноз волатильности','05  Совместные состояния','06  Акции и замеры'])

with tabs[0]:
    st.subheader('Как менялись отрасли')
    st.write('Каждая линия приведена к 100 на первой доступной дате выбранного периода. Рост до 110 означает увеличение значения индекса на 10% относительно начала периода.')
    v=selected.sort_values('TRADEDATE').copy()
    v['normal']=v.CLOSE/v.groupby('SECID').CLOSE.transform('first')*100
    v['отрасль']=v.SECID.map(SECTOR_NAMES)
    fig=px.line(v,x='TRADEDATE',y='normal',color='отрасль',color_discrete_map={SECTOR_NAMES[sec]:COLORS[sec] for sec in choices},
                custom_data=['SECID','CLOSE'],labels={'TRADEDATE':'Дата','normal':'Начало периода = 100','отрасль':'Отрасль'})
    fig.update_traces(hovertemplate='%{customdata[0]}<br>%{x|%d.%m.%Y}<br>Индекс: %{customdata[1]:.2f} п.<br>К началу: %{y:.1f}<extra>%{fullData.name}</extra>')
    fig.add_hline(y=100,line_dash='dash',line_color='#9caeb3')
    chart(decorate(fig))
    st.caption('Индексы приведены к единой шкале для сравнения динамики. Это не доходность портфеля с учётом дивидендов.')
    heat=selected.pivot(index='SECID',columns='TRADEDATE',values='bw_percentile').reindex(choices)
    fig=go.Figure(go.Heatmap(z=heat.values,x=heat.columns,y=[SECTOR_NAMES[x] for x in heat.index],zmin=0,zmax=1,
        colorscale='Viridis',colorbar=dict(title='Процентиль'),hovertemplate='%{y}<br>%{x|%d.%m.%Y}<br>Процентиль: %{z:.2f}<extra></extra>'))
    fig.update_layout(title='Ширина полос относительно собственной прошлой истории отрасли')
    chart(decorate(fig)); st.caption('Низкое значение означает узкие полосы относительно предыдущих 120 сессий; пустые участки — недостаточно истории для расчёта.')

with tabs[1]:
    st.subheader('Полосы Боллинджера и обнаруженные события')
    focus=st.selectbox('Отрасль для подробного просмотра',choices,format_func=lambda x:f'{SECTOR_NAMES[x]} · {x}')
    g=selected[selected.SECID.eq(focus)].sort_values('TRADEDATE')
    st.write('Линия — значение индекса в пунктах, средняя — SMA за 20 сессий, границы — два стандартных отклонения от неё. Маркеры обозначают момент, когда условие стало известно после закрытия дня.')
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,vertical_spacing=.08,row_heights=[.7,.3])
    for col,name,color in [('bb_upper','Верхняя полоса','#a1b5c5'),('bb_lower','Нижняя полоса','#a1b5c5'),('bb_mid','Средняя за 20 сессий','#df8b42'),('CLOSE','Закрытие индекса','#214f76')]:
        fig.add_trace(go.Scatter(x=g.TRADEDATE,y=g[col],name=name,line=dict(color=color,width=2 if col=='CLOSE' else 1.2)),row=1,col=1)
    for col,name,symbol,color in [('squeeze_entry','Начало сжатия','circle','#da693d'),('breakout_up','Пробой вверх','triangle-up','#26936f'),('breakout_down','Пробой вниз','triangle-down','#984fa3')]:
        sub=g[g[col].eq(True)]; fig.add_trace(go.Scatter(x=sub.TRADEDATE,y=sub.CLOSE,mode='markers',name=name,marker=dict(symbol=symbol,size=9,color=color)),row=1,col=1)
    fig.add_trace(go.Scatter(x=g.TRADEDATE,y=g.bw_percentile*100,name='Процентиль ширины',line=dict(color='#476f89')),row=2,col=1)
    fig.add_hline(y=10,line_dash='dash',line_color='#da693d',row=2,col=1)
    fig.update_yaxes(title_text='Пункты индекса',row=1,col=1); fig.update_yaxes(title_text='Процентиль, %',range=[0,100],row=2,col=1)
    fig.update_layout(title=f'{SECTOR_NAMES[focus]} · {focus}',height=680)
    chart(decorate(fig)); st.caption('Сжатие: ширина в нижних 10% собственной истории за предыдущие 120 сессий. Пробой: переход закрытия за полосу. Порог — исследовательское правило, не гарантия движения.')
    ready=selected[selected.bw_percentile.notna()]
    counts=ready.groupby('SECID').agg(сжатия=('squeeze_entry','sum'),пробои_вверх=('breakout_up','sum'),пробои_вниз=('breakout_down','sum')).reset_index()
    counts['Отрасль']=counts.SECID.map(SECTOR_NAMES)
    long=counts.melt(id_vars=['Отрасль'],value_vars=['сжатия','пробои_вверх','пробои_вниз'],var_name='Событие',value_name='Дней')
    long['Событие']=long['Событие'].map({'сжатия':'Начало сжатия','пробои_вверх':'Пробой вверх','пробои_вниз':'Пробой вниз'})
    fig=px.bar(long,x='Отрасль',y='Дней',color='Событие',barmode='group',title='Число сигналов по выбранным отраслям и датам',color_discrete_sequence=['#d97940','#369573','#a65a91'])
    chart(decorate(fig)); st.caption('Учитываются дни после прогрева процентиля; типы сигналов могут совпадать. Неравная длина доступных периодов влияет на число событий.')

with tabs[2]:
    st.subheader('Что происходило с риском после сжатия')
    st.write('Для каждого события подобран более ранний день того же индекса с близкими показателями риска, RVI и доходности. Точка — разность изменений лог-дисперсии; отрезок — 95%-й интервал. Ноль означает отсутствие измеренной разности.')
    st.info('Статистические интервалы и q-значения ниже относятся ко всей истории 2023–2026 годов и не пересчитываются фильтром дат. Фильтр отрасли действует. Точки и число событий под графиком учитывают выбранные даты.')
    f=effects[effects.sector.isin(choices)].copy(); f['Отрасль']=f.sector.map(SECTOR_NAMES); f=f.sort_values('mean')
    fig=go.Figure(go.Scatter(x=f['mean'],y=f['Отрасль'],mode='markers',marker=dict(size=11,color='#2b7286'),
        error_x=dict(type='data',array=f.high-f['mean'],arrayminus=f['mean']-f.low,symmetric=False),
        customdata=np.column_stack([f.n,f.q_BH]),hovertemplate='%{y}<br>Эффект: %{x:.3f}<br>Пар: %{customdata[0]}<br>q: %{customdata[1]:.3f}<extra></extra>'))
    fig.add_vline(x=0,line_dash='dash',line_color='#9eabb0'); fig.update_layout(title='Сопоставление после сжатия и контрольных дней · вся история',xaxis_title='Разность лог-изменений дисперсии')
    chart(decorate(fig,'Отрасль')); st.caption('Финансовый сектор имеет только 7 пар; интервалы и множественные сравнения не доказывают причинность. Ни одна из десяти прямых межотраслевых разностей не прошла q < 0,05.')
    ev=events[events.sector.isin(choices)&events.date.between(start,end)].copy()
    if ev.empty: st.info('В выбранном периоде нет сопоставленных событий.')
    else:
        ev['Отрасль']=ev.sector.map(SECTOR_NAMES)
        fig=px.strip(ev,x='Отрасль',y='effect',color='Отрасль',hover_data={'date':'|%d.%m.%Y','control_date':'|%d.%m.%Y','distance':':.2f'},title=f'Отдельные сопоставленные эпизоды в выбранном периоде · {len(ev)} пар')
        fig.add_hline(y=0,line_dash='dash',line_color='#9eabb0'); chart(decorate(fig,'Разность лог-изменений дисперсии'))
        st.caption('Каждая точка — одна пара дней; события могут быть зависимы по датам. По отдельным точкам нельзя делать вывод о значимости эффекта.')

with tabs[3]:
    st.subheader('Насколько хорошо прогнозируется будущая волатильность')
    st.write('Модели оценивают средний квадрат дневной доходности за следующие 10 сессий. QLIKE — ошибка прогноза дисперсии: меньше означает лучше. Одинаковые индексы и даты используются для всех методов.')
    st.warning('2026 год уже анализировался при разработке. Это ретроспективная проверка, а не независимый нетронутый тест.')
    pr=preds[preds.SECID.isin(choices)&preds.TRADEDATE.between(start,end)].copy()
    if pr.empty: st.info('Нет прогнозов в выбранном периоде. Прогнозы доступны только для проверочных дат 2026 года.')
    else:
        def qloss(actual,forecast):
            ratio=np.maximum(actual,1e-14)/np.maximum(forecast,1e-14)
            return ratio-np.log(ratio)-1
        labels={'optuna':'Бустинг + Optuna','har':'Линейный ориентир','v20':'Прошлый риск'}
        rows=[]
        for sec,g in pr.groupby('SECID'):
            for col,name in labels.items(): rows.append({'Отрасль':SECTOR_NAMES[sec],'Модель':name,'QLIKE':qloss(g.future_var10,g[col]).mean(),'Прогнозов':len(g)})
        met=pd.DataFrame(rows)
        fig=px.bar(met,x='Отрасль',y='QLIKE',color='Модель',barmode='group',hover_data=['Прогнозов'],title='Сравнение ошибок по отраслям · выбранные проверочные даты',color_discrete_sequence=['#2b7286','#d28544','#9caeb3'])
        chart(decorate(fig,'QLIKE: меньше — лучше')); st.caption('Различия столбцов — описательные. Значимость общей разности проверялась на всей проверочной выборке.')
        which=st.selectbox('Отрасль для графика прогноза',sorted(pr.SECID.unique()),format_func=lambda x:f'{SECTOR_NAMES[x]} · {x}')
        g=pr[pr.SECID.eq(which)].sort_values('TRADEDATE')
        fig=go.Figure()
        for col,name,color in [('future_var10','Фактический последующий риск','#183d60'),('optuna','Прогноз бустинга','#d0793c'),('har','Линейный прогноз','#548f6c')]:
            fig.add_trace(go.Scatter(x=g.TRADEDATE,y=np.sqrt(g[col])*100,name=name,line=dict(color=color)))
        fig.update_layout(title=f'{SECTOR_NAMES[which]}: прогноз на дату и известный позднее исход')
        chart(decorate(fig,'Корень дисперсии, % за день'))
        st.caption('По оси времени — дата прогноза. Фактическое значение становится известно только после следующих 10 сессий; показано для оценки модели задним числом.')
        with st.expander('Статистическое сравнение ошибок на полной выборке 2026 года'):
            st.write('Разность отрицательна, если бустинг ошибался меньше ориентира. Интервалы и q рассчитаны заранее для всех пяти отраслей и не меняются с фильтрами.')
            st.dataframe(model_comp.rename(columns={'ориентир':'сравнение с','n':'прогнозов','dates':'дат','mean':'разность QLIKE','low':'нижняя граница','high':'верхняя граница','q_BH':'q BH'}),hide_index=True)

with tabs[4]:
    st.subheader('Совместные состояния пяти отраслей')
    st.write('Кластеризация K-means обучена на прошлых данных и группирует рыночные даты по совместным признакам всех пяти отраслей. Группы не являются доказанными режимами или потоками капитала.')
    st.info('Группы ниже относятся только к последнему разбиению, с 2026 года. Номера кластеров условны. Фильтр дат действует; построение состояний всегда учитывает все пять отраслей, а фильтр отраслей выбирает столбцы профиля.')
    s=states[(states.fold=='2026-01') & states.TRADEDATE.between(start,end)]
    if s.empty: st.info('Нет дат последнего разбиения в выбранном периоде.')
    else:
        fields=[f'{sec}_bw_percentile' for sec in choices]
        summary=s.groupby('state')[fields].mean()
        fig=go.Figure(go.Heatmap(z=summary.values,x=[SECTOR_NAMES[x] for x in choices],y=[f'Группа {x}' for x in summary.index],zmin=0,zmax=1,colorscale='Viridis',text=np.round(summary.values,2),texttemplate='%{text}',colorbar=dict(title='Процентиль')))
        fig.update_layout(title=f'Средний процентиль ширины полос в группах · {len(s)} дат')
        chart(decorate(fig)); st.caption('Ближе к 0 — полосы в среднем уже своей предшествующей истории; это описание группы на выбранных датах, а не прогноз.')
        timeline=go.Figure(go.Scatter(x=s.TRADEDATE,y=s.state,mode='markers',marker=dict(color=s.state,colorscale='Viridis',size=7),hovertemplate='%{x|%d.%m.%Y}<br>Группа %{y}<extra></extra>'))
        timeline.update_layout(title='Разметка состояний во времени',height=300); chart(decorate(timeline,'Номер группы'))
        st.dataframe(s.groupby('state').size().rename('Торговых дат').reset_index().rename(columns={'state':'Группа'}),hide_index=True)

with tabs[5]:
    st.subheader('Акции в даты отраслевых событий')
    st.write('Доходность и оборот акций из выборки помогают рассмотреть выбранное событие. Исторические веса и состав индекса не восстановлены, поэтому вклад отдельных бумаг в изменение индекса не рассчитан.')
    es=stocks[stocks.SECID_sector.isin(choices)&stocks.TRADEDATE.between(start,end)].copy()
    if es.empty: st.info('В выбранном периоде нет событий с акциями.')
    else:
        sector_focus=st.selectbox('Отрасль события',sorted(es.SECID_sector.dropna().unique()),format_func=lambda x:f'{SECTOR_NAMES[x]} · {x}',key='stock_sector')
        available=es[es.SECID_sector.eq(sector_focus)]
        date=st.selectbox('Дата события',sorted(available.TRADEDATE.unique(),reverse=True),format_func=lambda x:pd.Timestamp(x).strftime('%d.%m.%Y'))
        g=available[available.TRADEDATE.eq(date)].copy().sort_values('LOG_RETURN_1D',ascending=False)
        g['Доходность, %']=g.LOG_RETURN_1D*100
        fig=px.bar(g,x='SECID_stock',y='Доходность, %',color='Доходность, %',color_continuous_scale='RdBu',color_continuous_midpoint=0,
                   hover_data={'SHORTNAME':True,'VALUE':':,.0f','SECID_stock':True},title=f'{SECTOR_NAMES[sector_focus]} · движение акций {pd.Timestamp(date):%d.%m.%Y}')
        chart(decorate(fig,'Лог-доходность за день, %')); st.caption('Отсутствующие акции не интерпретируются как нулевая доходность. Оборот указан в рублях во всплывающей подсказке.')
        st.dataframe(g[['SECID_stock','SHORTNAME','Доходность, %','VALUE']].rename(columns={'SECID_stock':'Тикер','SHORTNAME':'Компания','VALUE':'Оборот, руб.'}),hide_index=True)
    st.divider(); st.subheader('Стоимость обработки данных')
    bf=B/'benchmark_scaling.csv'
    if bf.exists():
        bench=pd.read_csv(bf); full=bench[bench.input_rows.eq(bench.input_rows.max())].copy()
        full['Медиана, мс']=full.median_s*1000
        stage={'read':'Чтение','rolling':'Подготовка','join_aggregate':'Слияние'}
        full['Этап']=full.stage.map(stage)
        fig=px.bar(full,x='method',y='Медиана, мс',color='method',facet_col='Этап',log_y=True,
                   hover_data={'input_rows':True,'n':True},title='Медиана времени одинаковых операций · наибольшая выборка')
        fig.update_layout(showlegend=False); chart(decorate(fig))
        st.caption('Локальные данные, прогретый кэш ОС, логарифмическая шкала. Сетевые задержки в замерах отсутствуют; подробные условия — в ноутбуке 2.5.')
    else: st.info('Для графика времени сначала выполните ноутбук 2.5.')

st.divider()
st.caption('Научные ограничения: небольшое число эпизодов сжатия; ретроспективно выбранные гипотезы; 2026 год ранее изучен; исторические веса акций не восстановлены; полная проверка времени публикации внешних факторов остаётся открытой.')
