"""Иллюстрации режимов и проверка событий по календарным блокам."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from IPython.display import display, Markdown
from .trend_study import REG, KEY
from .config import SECTOR_NAMES

COLORS=['#18836a','#c44b48','#4480b2','#c3bdaf']


def save(fig,d,name):
    fig.savefig(d/(name+'.png'),dpi=140,bbox_inches='tight')
    plt.show()
    plt.close(fig)


def regimes(p,d):
    p=p.copy()
    p['run']=p.regime.ne(p.regime.shift())|p.SECID.ne(p.SECID.shift())
    runs=p.groupby(['SECID','regime',p.run.cumsum()]).size()
    freq=pd.crosstab(p.SECID,p.regime)[REG]
    freq.to_csv(d/'days.csv')
    runs.rename('sessions').to_csv(d/'runs.csv')
    for start,label in [('2023','вся история'),('2026','2026 год')]:
        fig,axes=plt.subplots(5,1,figsize=(14,10),sharex=True,layout='constrained')
        for ax,(s,g) in zip(axes,p[p.TRADEDATE>=start].groupby('SECID')):
            x=np.arange(len(g))
            for r,color in zip(REG,COLORS):
                ax.fill_between(x,0,1,where=g.regime.eq(r),step='mid',color=color,alpha=.32,transform=ax.get_xaxis_transform())
            for y,col,title in [('CLOSE','#122c46','Закрытие'),('bb_mid','#b05c00','SMA20'),('sma50','#72579e','SMA50')]:
                ax.plot(x,g[y],color=col,lw=1.2,label=title)
            ax.set_title(s+' · '+SECTOR_NAMES[s],loc='left',fontsize=10)
            ax.set_ylabel('пункты')
        ticks=np.linspace(0,len(g)-1,10,dtype=int)
        ax.set_xticks(ticks,g.TRADEDATE.dt.strftime('%d.%m.%y').iloc[ticks])
        axes[0].legend(ncol=3,loc='upper right',fontsize=8)
        fig.suptitle('Режим перед сессией · '+label+'     |     зелёный — рост, красный — снижение, синий — флэт, серый — смешанный, белый — нет оценки',fontsize=11)
        save(fig,d,'timeline'+start)
    fig,ax=plt.subplots(1,3,figsize=(16,4),layout='constrained')
    pct=freq.div(freq.sum(axis=1),axis=0)*100
    pct.plot.barh(stacked=True,color=COLORS,ax=ax[0],legend=False)
    ax[0].set(title='Доля размеченных сессий, %',ylabel='')
    for bar in ax[0].containers: ax[0].bar_label(bar,fmt='%.0f',label_type='center',color='white')
    runs.groupby(level=[0,1]).mean().unstack()[REG].plot.bar(ax=ax[1],color=COLORS,legend=False,rot=20)
    ax[1].set(title='Средняя длина серии, сессий',xlabel='')
    t=pd.crosstab(p.regime,p.groupby('SECID').regime.shift(-1),normalize='index').reindex(index=REG,columns=REG)*100
    t.to_csv(d/'transition.csv')
    heat(ax[2],t,'Следующая сессия, % · все индексы','Blues')
    fig.suptitle('Слева и в центре порядок цветов: рост, снижение, флэт, смешанный. Справа строки — исходный режим.')
    save(fig,d,'regimes')


def heat(ax,t,title,cmap):
    v=np.nanmax(abs(t.values)) or 1
    ax.imshow(t,cmap=cmap,aspect='auto',vmin=-v if cmap=='RdBu' else 0,vmax=v)
    ax.set_xticks(range(len(t.columns)),t.columns,rotation=25,ha='right')
    ax.set_yticks(range(len(t)),t.index)
    ax.set_title(title,fontsize=11)
    for (i,j),val in np.ndenumerate(t.to_numpy()):
        ax.text(j,i,'—' if pd.isna(val) else f'{val:.1f}',ha='center',va='center',color='white' if abs(val)>.6*v else 'black')


def outcomes(p,stocks,d):
    p=p.copy()
    inside=p.pct.between(0,1).groupby(p.SECID)
    p['back']=pd.concat([inside.shift(-i) for i in range(1,6)],axis=1).eq(True).any(axis=1)
    a=stocks[stocks.range_ready].groupby(['TRADEDATE','SECTOR_CODE']).agg(up=('range_up','mean'),down=('range_down','mean'),available=('SECID','size'))
    a.index.names=KEY
    e=p[p.side.ne(0)].dropna(subset=['regime','prior_quiet','end20','angle']).join(a,on=KEY).copy()
    e['share']=100*e.up.where(e.side>0,e.down)
    e['direction']=np.where(e.side>0,'Вверх','Вниз')
    e['context']=np.select([e.regime.eq('Флэт'),e.regime.eq('Смешанный'),e.side.eq(e['Бычий']-e['Медвежий'])],
                           ['Флэт','Смешанный','По тренду'],default='Против тренда')
    e['degrees']=pd.cut(e.angle,[0,15,30,45,91],right=False,labels=['<15°','15–<30°','30–<45°','≥45°'])
    e['breadth']=pd.cut(e.share,[-1,25,50,100],labels=['≤25%','25–50%','>50%'])
    for h in [5,10,20]:
        e[f'r{h}']=100*e.side*e[f'future_ret{h}']
    e['cont']=100*e.r10.gt(0)
    e['return5']=100*e.back
    e.to_parquet(d/'events.parquet',index=False)
    return e


def illustrate(p,e,d):
    fig,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    for ax,(_,a) in zip(axes.flat,e.sort_values('angle').iloc[np.linspace(0,len(e)-1,4,dtype=int)].iterrows()):
        g=p[p.SECID==a.SECID].reset_index(drop=True)
        i=g.index[g.TRADEDATE==a.TRADEDATE][0]
        g=g.iloc[i-12:i+11]
        x=g.index-i
        ax.fill_between(x,g.bb_lower,g.bb_upper,color='#deedf4')
        ax.plot(x,g.bb_upper,color='#337496',label='Границы ±2σ')
        ax.plot(x,g.bb_lower,color='#337496')
        ax.plot(x,g.bb_mid,'--',color='#bf7200',label='SMA20')
        ax.plot(x,g.CLOSE,'.-',color='#182d41',label='Закрытие')
        ax.axvspan(-1,0,color='#c44b48',alpha=.2)
        ax.scatter(0,a.CLOSE,color='#c44b48',zorder=4)
        ax.set_title(f'{a.SECID} · {a.TRADEDATE:%d.%m.%Y} · {a.direction} · {a.regime}\nУгол {a.angle:.1f}° · глубина {a.strength:.2f} ATR · возврат за 5 дней: {"да" if a.back else "нет"}',fontsize=11)
        ax.set(ylabel='Пункты',xlabel='Сессии от выхода (0)')
    axes[0,0].legend(fontsize=8,ncol=3)
    fig.suptitle('Выход за полосу · примеры по рангу угла от минимума до максимума. Красная зона — шаг пересечения')
    save(fig,d,'examples')


def summarize(p,e,ml,d):
    from .research_models import bootstrap
    calendar=sorted(p.TRADEDATE.unique())
    rows=[]
    for col in ['context','degrees','prior_quiet','breadth','SECID']:
        for k,g in e.groupby(col,observed=True):
            b=bootstrap(g.r10,g.TRADEDATE,calendar)
            rows.append([col,str(k),len(g),g.r5.mean(),b['mean'],g.r20.mean(),b['low'],b['high'],g.cont.mean(),g.return5.mean(),g.strength.mean()])
    table=pd.DataFrame(rows,columns=['Разрез','Группа','N','5 сессий','10 сессий','20 сессий','Низ 95%','Верх 95%','Продолжение, %','Возврат, %','Глубина, ATR'])
    table.to_csv(d/'results.csv',index=False)
    display(table.replace({'context':'Тренд','degrees':'Угол','prior_quiet':'Сжатие','breadth':'Участие','SECID':'Индекс','1.0':'Было','0.0':'Нет'}).round(2))
    t=e.groupby(['regime','direction']).agg(Выходы=('side','size'),Продолжение=('cont','mean'),Возврат=('return5','mean'),Доходность=('r10','mean'))
    display(t.rename_axis(['Режим','Выход']).round(2))
    fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    group=e.groupby(['SECID','degrees'],observed=True)
    for ax,v,title in zip(axes,[group.size(),group.r10.mean(),group.return5.mean()],['Число выходов','По направлению за 10 сессий, %','Возврат за 5 сессий, %']):
        heat(ax,v.unstack(),title,'RdBu' if ax==axes[1] else 'Blues')
    fig.suptitle('Отрасли и угол выхода · прочерк означает отсутствие событий. Оценки по единичным случаям ненадёжны.')
    save(fig,d,'sectors')
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for ax,(col,title) in zip(axes.flat,[('context','Предшествующий режим'),('degrees','Угол выхода'),('prior_quiet','Сжатие в предыдущие 5 дней'),('breadth','Доля акций с пробоем диапазона')]):
        a=table[table.Разрез==col]
        y=np.arange(len(a))
        ax.hlines(y,a['Низ 95%'],a['Верх 95%'],lw=3)
        ax.scatter(a['10 сессий'],y,color='#b54831',zorder=4)
        ax.set_yticks(y,[f'{k} (n={n})' for k,n in zip(a.Группа.replace({'1.0':'Было','0.0':'Нет'}),a.N)])
        ax.axvline(0,color='grey',ls='--')
        ax.set(title=title,xlabel='Направленная лог-доходность за 10 сессий, %')
        ax.margins(y=.25)
    fig.suptitle('Точка — среднее, линия — 95% блочный интервал среднего. Интервалы не проверяют разность групп.')
    save(fig,d,'effects')
    fig,axes=plt.subplots(1,2,figsize=(14,4),layout='constrained')
    ml.set_index('Индекс')[['risk','bands','ohlc','trend']].set_axis(['Прошлый риск','Полосы','Янг–Чжан','С трендом'],axis=1).plot.bar(ax=axes[0],rot=20)
    axes[0].set_ylabel('QLIKE · меньше лучше')
    axes[0].legend(fontsize=8,ncol=2)
    axes[1].hlines(ml.Индекс,ml.low,ml.high,lw=3)
    axes[1].scatter(ml['mean'],ml.Индекс,color='#bb482c',zorder=4)
    axes[1].axvline(0,color='grey',ls='--')
    axes[1].set_xlabel('Изменение QLIKE к полосам · левее нуля лучше')
    fig.suptitle('2026 · четыре бустинга на общих датах. Справа — парная разность ошибок и 95% интервал')
    save(fig,d,'models')
    a=ml.iloc[0]
    display(Markdown(f"""**Результат по трендам.** На {e.TRADEDATE.nunique()} датах найдено {len(e)} пригодных выходов. За пять сессий внутрь канала вернулись {e.back.mean():.1%} наблюдений. Через десять сессий движение в сторону выхода сохранилось в {e.cont.mean():.1f}% случаев. Это разные критерии. Возврат возможен и за счёт расширения полос.

**Прогноз.** На {int(a.dates)} датах средняя QLIKE изменилась с {a.bands:.4f} до {a.trend:.4f}. Парная разность {a['mean']:+.4f}, 95% интервал [{a.low:+.4f}, {a.high:+.4f}], q = {a.q:.3f}. При уровне 5% {'различие обнаружено' if a.q<.05 else 'убедительного различия нет'}. Оценён весь набор новых признаков, вклад одного угла отдельно не выделен."""))
