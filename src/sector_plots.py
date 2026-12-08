"""Иллюстрации для отраслевого исследования. Все подписи на русском языке."""
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from .sector_study import DEST,SECTORS
from .config import SECTOR_NAMES


def save(name):
    (DEST/'figures').mkdir(parents=True,exist_ok=True)
    plt.savefig(DEST/'figures'/f'{name}.png',dpi=150,bbox_inches='tight')
    plt.show()


def overview(panel,year=2026):
    fig,axes=plt.subplots(2,1,figsize=(14,9),layout='constrained')
    for ax,selected,title in [(axes[0],panel,'Вся история индексов: ноябрь 2023 — ноябрь 2026'),
                              (axes[1],panel[panel.TRADEDATE.dt.year==year],f'Детальный вид за {year} год')]:
        pivot=selected.pivot(index='TRADEDATE',columns='SECID',values='CLOSE')
        for sec in SECTORS:
            ax.plot(pivot.index,100*pivot[sec]/pivot[sec].iloc[0],label=SECTOR_NAMES[sec])
        ax.axhline(100,color='gray',ls='--',lw=.8)
        ax.set(title=title,ylabel='Индекс к началу периода, 100')
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3 if ax==axes[0] else 2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
        ax.grid(alpha=.2)
    axes[0].legend(loc='upper left',ncol=3,fontsize=8)
    save('01_индексы_полная_история_и_год')


def bollinger_examples(panel):
    fig,axes=plt.subplots(5,1,figsize=(14,16),layout='constrained',sharex=True)
    for ax,sec in zip(axes,SECTORS):
        g=panel[(panel.SECID==sec)&(panel.TRADEDATE.dt.year==2026)]
        ax.plot(g.TRADEDATE,g.CLOSE,label='Значение индекса',color='#254c78')
        ax.plot(g.TRADEDATE,g.bb_mid,label='Среднее за 20 дней',color='#df8125')
        ax.fill_between(g.TRADEDATE,g.bb_lower,g.bb_upper,alpha=.16,color='#7296bd',label='Полосы Боллинджера')
        ev=g[g.squeeze_entry]
        ax.scatter(ev.TRADEDATE,ev.CLOSE,marker='o',s=24,c='#c42d43',label='Начало сжатия',zorder=4)
        up=g[g.breakout_up.eq(1)]
        down=g[g.breakout_down.eq(1)]
        ax.scatter(up.TRADEDATE,up.CLOSE,marker='^',s=22,c='#2d985d',label='Пробой вверх',zorder=4)
        ax.scatter(down.TRADEDATE,down.CLOSE,marker='v',s=22,c='#8b50ac',label='Пробой вниз',zorder=4)
        ax.set(title=f'{SECTOR_NAMES[sec]} — {sec}',ylabel='Пункты индекса')
        ax.grid(alpha=.2)
    axes[0].legend(ncol=3,fontsize=8,loc='upper center',bbox_to_anchor=(.5,1.3))
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
    save('02_полосы_пять_отраслей_2026')


def comparative(panel,states):
    fig,axes=plt.subplots(3,1,figsize=(14,11),layout='constrained',sharex=True)
    p=panel.pivot(index='TRADEDATE',columns='SECID',values='bw_percentile')
    im=axes[0].pcolormesh(mdates.date2num(p.index.to_pydatetime()),np.arange(5),
                          p[SECTORS].T.to_numpy(),shading='nearest',vmin=0,vmax=1,cmap='viridis')
    axes[0].invert_yaxis()
    axes[0].set_yticks(range(5),[SECTOR_NAMES[x] for x in SECTORS])
    axes[0].set(title='Сжатие относительно собственной истории отрасли')
    fig.colorbar(im,ax=axes[0],label='Исторический процентиль ширины полос')
    rel=panel.pivot(index='TRADEDATE',columns='SECID',values='CLOSE')
    ratio=rel.MOEXIT/rel.MOEXOG
    ratio=100*ratio/ratio.iloc[0]
    mean=ratio.rolling(20).mean(); std=ratio.rolling(20).std(ddof=0)
    axes[1].plot(ratio.index,ratio,label='Отношение IT к нефтегазу')
    axes[1].plot(mean.index,mean,label='Среднее за 20 дней')
    axes[1].fill_between(mean.index,mean-2*std,mean+2*std,alpha=.15,label='Полосы ±2 отклонения')
    axes[1].legend(loc='upper left',fontsize=8)
    axes[1].set(title='Относительная динамика: IT / нефть и газ',ylabel='Отношение, начало = 100')
    for sec in SECTORS:
        x=panel[panel.SECID==sec]
        axes[2].plot(x.TRADEDATE,x.relative20*100,label=SECTOR_NAMES[sec])
    axes[2].axhline(0,color='gray',ls='--',lw=.8)
    axes[2].set(title='Относительная сила: сектор минус среднее пяти секторов за 20 сессий',ylabel='Разность лог-доходностей × 100')
    axes[2].legend(ncol=3,fontsize=8,loc='upper left')
    for ax in axes: ax.grid(alpha=.15)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
    save('03_сжатие_относительная_сила')


def model_graphs(summary,pred,diagnostics):
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    labels={'optuna':'Бустинг + Optuna','har':'Линейный ориентир','v20':'Прошлый риск','без_макрофакторов':'Без макрофакторов','только_своя_отрасль':'Только своя отрасль'}
    axes[0].bar([labels[x] for x in summary['модель']],summary.qlike,color=['#275b88','#e09639','#99a6b1'])
    axes[0].set(title='Ошибка прогноза по 5 индексам за 2026 год',ylabel='QLIKE: меньше — лучше')
    axes[0].tick_params(axis='x',rotation=22,labelsize=8)
    by=pred.groupby('SECID').apply(lambda g:pd.Series({
        'Бустинг':np.mean(g.future_var10/g.optuna-np.log(g.future_var10/g.optuna)-1),
        'Линейный':np.mean(g.future_var10/g.har-np.log(g.future_var10/g.har)-1)}),include_groups=False)
    by.index=[SECTOR_NAMES[x] for x in by.index]
    by.plot.bar(ax=axes[1],rot=25)
    axes[1].set(title='Ошибка прогноза по секторам',xlabel='',ylabel='QLIKE: меньше — лучше')
    axes[1].legend(loc='upper left',fontsize=8)
    save('04_сравнение_прогнозов')


def drivers(panel):
    daily=panel.groupby('TRADEDATE')[['cny','usdrub','rgbi','brent_rub','gold']].first()
    names={'cny':'Официальный курс CNY/RUB','usdrub':'Официальный курс USD/RUB',
           'rgbi':'Индекс гособлигаций RGBI','brent_rub':'Фьючерс Brent × официальный USD/RUB',
           'gold':'Учётная цена золота ЦБ'}
    fig,axes=plt.subplots(2,1,figsize=(14,8),layout='constrained')
    for ax,frame,title in [(axes[0],daily,'Драйверы за весь период'),(axes[1],daily[daily.index.year==2026],'Драйверы за 2026 год')]:
        for col in names:
            series=frame[col].dropna()
            if len(series): ax.plot(series.index,100*series/series.iloc[0],label=names[col])
        ax.set(title=title,ylabel='Начало периода = 100')
        ax.grid(alpha=.2)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3 if ax==axes[0] else 2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
    axes[0].legend(loc='upper left',ncol=2,fontsize=8)
    save('05_макроэкономические_драйверы')


def state_profiles(states):
    selected=states[states.fold=='2026-01']
    if selected.empty: return
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for ax,feature,title in [(axes[0],'bw_percentile','Процентиль ширины полос'),
                             (axes[1],'ret5','Лог-доходность за пять сессий × 100')]:
        table=selected.groupby('state')[[f'{sec}_{feature}' for sec in SECTORS]].mean()
        if feature=='ret5':
            table=table*100
            maximum=max(abs(table.to_numpy().min()),abs(table.to_numpy().max()),1e-8)
            im=ax.imshow(table.to_numpy(),aspect='auto',cmap='RdBu',vmin=-maximum,vmax=maximum)
        else:
            im=ax.imshow(table.to_numpy(),aspect='auto',cmap='viridis',vmin=0,vmax=1)
        ax.set_yticks(range(len(table.index)),[f'Группа {i}' for i in table.index])
        ax.set_xticks(range(len(SECTORS)),[SECTOR_NAMES[x] for x in SECTORS],rotation=30,ha='right')
        ax.set(title=title)
        for i in range(len(table.index)):
            for j in range(len(SECTORS)):
                ax.text(j,i,f'{table.iloc[i,j]:.2f}',ha='center',va='center',fontsize=8,
                        bbox=dict(boxstyle='round',facecolor='white',alpha=.7,edgecolor='none'))
        fig.colorbar(im,ax=ax,shrink=.8)
    save('06_профили_совместных_состояний')


def atr_rsi(panel):
    fig,axes=plt.subplots(2,1,figsize=(14,7),layout='constrained',sharex=True)
    for sec in SECTORS:
        g=panel[(panel.SECID==sec)&(panel.TRADEDATE.dt.year==2026)]
        axes[0].plot(g.TRADEDATE,g.atr_pct*100,label=SECTOR_NAMES[sec])
        axes[1].plot(g.TRADEDATE,g.rsi,label=SECTOR_NAMES[sec])
    axes[0].set(title='Диапазон колебаний отраслевых индексов: ATR',ylabel='ATR / закрытие, %')
    axes[1].set(title='Индекс относительной силы RSI',ylabel='RSI, 0–100')
    axes[1].axhline(70,color='gray',ls='--',lw=.8)
    axes[1].axhline(30,color='gray',ls='--',lw=.8)
    axes[1].set_ylim(0,100)
    for ax in axes: ax.grid(alpha=.2)
    axes[0].legend(loc='upper left',ncol=3,fontsize=8)
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
    save('07_ATR_и_RSI_секторов')
