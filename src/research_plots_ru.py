"""Рисунки для интерпретации исследования и его ограничений."""
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from .pattern_study import OUT
from .research_models import loss
from .config import SECTOR_NAMES

FIG=OUT/'figures_ru'

def save(fig,name):
    FIG.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/(name+'.png'),dpi=160,bbox_inches='tight')
    plt.show()


def examples(d):
    """Фиксированные по дате примеры; дата сигнала не подменяется датой экстремума."""
    fig,axes=plt.subplots(3,1,figsize=(13,12),layout='constrained')
    found=[]
    for ax,(column,title) in zip(axes,[('entry','Сжатие полос'),('w','W-дно: два минимума'),('m','M-вершина: два максимума')]):
        eligible=d[(d[column]==1)&d.TRADEDATE.between('2025-03-01','2026-08-01') & d.ready]
        if eligible.empty:
            ax.text(.5,.5,'Подходящие сигналы не найдены',ha='center')
            continue
        row=eligible.sort_values(['TRADEDATE','SECID']).iloc[len(eligible)//2]
        s=d[(d.SECID==row.SECID)&(d.SEGMENT_ID==row.SEGMENT_ID)].sort_values('TRADEDATE').copy()
        s['mean']=s.CLOSE.rolling(20).mean()
        std=s.CLOSE.rolling(20).std(ddof=0)
        s['upper']=s['mean']+2*std
        s['lower']=s['mean']-2*std
        pos=np.flatnonzero(s.TRADEDATE.to_numpy()==row.TRADEDATE.to_datetime64())[0]
        if column in ('w','m'):
            first=np.flatnonzero(s.TRADEDATE.to_numpy()==getattr(row,column+'_first_date').to_datetime64())[0]
            start=max(0,first-8)
        else:
            start=max(0,pos-35)
        s=s.iloc[start:pos+12]
        ax.plot(s.TRADEDATE,s.CLOSE,label='Закрытие акции',color='#173a6e',linewidth=1.8)
        ax.plot(s.TRADEDATE,s['mean'],label='Средняя цена за 20 сессий',color='#d48527')
        ax.plot(s.TRADEDATE,s.upper,color='#899ab4',label='Верхняя и нижняя полосы',lw=1)
        ax.plot(s.TRADEDATE,s.lower,color='#899ab4',lw=1)
        ax.scatter([row.TRADEDATE],[row.CLOSE],color='#c7333c',s=55,zorder=5,label='День подтверждения')
        ax.axvline(row.TRADEDATE,color='#c7333c',alpha=.5,ls='--')
        info={}
        if column in ('w','m'):
            dates=[getattr(row,column+'_first_date'),getattr(row,column+'_neck_date'),getattr(row,column+'_second_date')]
            vals=[float(s.loc[s.TRADEDATE.eq(day),'CLOSE'].iloc[0]) for day in dates]
            ax.plot(dates,vals,color='#973da0',lw=2.8,marker='o',label='Опорные точки фигуры',zorder=4)
            for day,val,number in zip(dates,vals,['1','2','3']):
                ax.annotate(number,(day,val),xytext=(0,12 if column=='m' else -18),textcoords='offset points',ha='center',weight='bold',color='#753080')
            info=dict(первая_точка=dates[0],средняя_точка=dates[1],вторая_точка=dates[2])
        company=str(row.SHORTNAME) if pd.notna(row.SHORTNAME) else row.SECID
        sector=SECTOR_NAMES.get(row.SECTOR_CODE,row.SECTOR_CODE)
        ax.set(title=f'{title} | {company} ({row.SECID}), {sector}\nСигнал: {row.TRADEDATE:%d.%m.%Y}',ylabel='Цена закрытия, руб.')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),fontsize=8,ncol=3,framealpha=.9)
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4,maxticks=7))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d.%m.%y'))
        ax.grid(alpha=.2)
        found.append(dict(тип=title,тикер=row.SECID,компания=company,отрасль=sector,дата_сигнала=row.TRADEDATE,цена=row.CLOSE,**info))
    save(fig,'01_примеры_паттернов')
    return pd.DataFrame(found)


def plot_all(d,states,ensemble,metrics,contrasts,har,stability,motifs):
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    q=contrasts[(contrasts.h==10)&(contrasts.outcome=='effect')&(contrasts.block==20)]
    q=q[q['subset'].isin(['MOEXCN','MOEXFN','MOEXIT','MOEXMM','MOEXOG'])]
    q=q[q.design=='issuer_history'].sort_values('mean')
    axes[0,0].errorbar(q['mean'],range(len(q)),xerr=[q['mean']-q.low,q.high-q['mean']],fmt='o',capsize=3)
    axes[0,0].set_yticks(range(len(q)),[SECTOR_NAMES.get(x,x) for x in q['subset']])
    axes[0,0].axvline(0,color='gray',ls='--')
    axes[0,0].set(title='Сжатие и последующий риск по секторам',xlabel='Эффект и 95% интервал')
    s=states[states.fold=='2026-01']
    axes[0,1].plot(s.TRADEDATE,s.RVI_CLOSE,color='#244e80',lw=1,label='RVI — ожидаемая волатильность рынка')
    axes[0,1].fill_between(s.TRADEDATE,0,s.RVI_CLOSE,where=s.hmm.eq(1),color='#e47f64',alpha=.35,label='Режим высокой дисперсии IMOEX по модели')
    axes[0,1].set(title='Оценённые рыночные состояния',ylabel='RVI — ожидаемая волатильность рынка')
    axes[0,1].legend(fontsize=8)
    axes[0,1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[0,1].xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
    data=ensemble.copy()
    for col,name in [('persistence','Прошлый риск'),('boost','Бустинг'),('trees','Случайные деревья'),('ensemble','Ансамбль')]:
        axes[1,0].bar(name,loss(data.future10,data[col]).mean())
    axes[1,0].set(title='Ошибка прогнозов за 2026 год',ylabel='Потеря QLIKE, меньше — лучше')
    axes[1,0].tick_params(axis='x',rotation=12)
    st=stability[stability.k==4]
    axes[1,1].plot(st.fold,st.ARI_seed,'o-',label='Другая инициализация')
    axes[1,1].plot(st.fold,st.ARI_period,'s-',label='Укороченная история')
    axes[1,1].set(title='Устойчивость разметки форм',ylabel='Индекс согласия ARI',ylim=(-.05,1.05),xlabel='Начало проверочного периода')
    axes[1,1].legend(fontsize=8)
    for ax in axes.flat: ax.grid(alpha=.2)
    save(fig,'02_секторы_режимы_прогнозы')

    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    daily=ensemble.groupby('TRADEDATE')[['future10','ensemble']].mean()
    axes[0,0].plot(daily.index,np.sqrt(daily.future10)*100,label='Фактический последующий риск',alpha=.8)
    axes[0,0].plot(daily.index,np.sqrt(daily.ensemble)*100,label='Прогноз ансамбля',alpha=.8)
    axes[0,0].set(title='Средний риск по доступным акциям',ylabel='Корень средней дисперсии, % за день')
    axes[0,0].legend(fontsize=8)
    axes[0,0].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[0,0].xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
    for scheme,g in har.groupby('scheme'):
        axes[0,1].plot(g.fold,g.qlike,'o-',label=scheme)
    axes[0,1].set(title='Простой прогноз риска по кварталам',ylabel='Потеря QLIKE',xlabel='Начало проверочного периода')
    axes[0,1].legend(fontsize=8)
    axes[0,1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[0,1].xaxis.set_major_formatter(mdates.DateFormatter('%m.%Y'))
    for cluster,g in motifs.groupby('cluster'):
        q=np.sqrt(g.observed)*100
        axes[1,0].boxplot(q.clip(upper=q.quantile(.99)),positions=[int(cluster)],widths=.5,showfliers=False)
    axes[1,0].set(title='Последующий риск по формам полос',xlabel='Номер формы',ylabel='Волатильность, % за день')
    examples_count=motifs.groupby('cluster').size()
    axes[1,1].bar([str(i) for i in examples_count.index],examples_count)
    axes[1,1].set(title='Число окон по формам в 2026 году',xlabel='Номер формы',ylabel='Число окон')
    for ax in axes.flat: ax.grid(alpha=.2)
    save(fig,'03_динамика_и_формы')
