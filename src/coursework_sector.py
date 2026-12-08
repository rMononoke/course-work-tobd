"""Диагностика сопоставимости и объяснимые результаты исследования 2.4."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .config import SECTOR_NAMES
from .pattern_study import OUT
from .research_models import bootstrap, loss
from .sector_study import DEST, SECTORS


def data_quality(panel):
    bad=panel.loc[panel.ohlc_suspect,['SECID','TRADEDATE','OPEN','HIGH','LOW','CLOSE','atr_pct']]
    exposure=panel.loc[panel.SECID.eq('MOEXIT') & panel.TRADEDATE.between('2025-03-14','2025-04-04'),
                       ['TRADEDATE','atr_pct','ohlc_suspect']]
    bad.to_csv(DEST/'ohlc_review.csv',index=False)
    exposure.to_csv(DEST/'atr_exclusion.csv',index=False)
    return bad,exposure


def matching_checks(events,panel):
    """Проверка баланса, неопределённости и дополнительной чувствительности."""
    rows=[]
    for label,group in [('Все пары',events),('Расстояние не более 0,5',events[events.distance.le(.5)])]:
        for col,name in [('log_v20','Логарифм прошлой дисперсии'),('log_rvi','Логарифм RVI'),
                         ('ret5','Доходность за 5 сессий')]:
            e=group['event_'+col]
            c=group['control_'+col]
            pooled=np.sqrt((e.var(ddof=1)+c.var(ddof=1))/2)
            rows.append(dict(выборка=label,признак=name,пар=len(group),
                             среднее_события=e.mean(),среднее_контроля=c.mean(),
                             смещение_SMD=(e.mean()-c.mean())/pooled if pooled>0 else np.nan))
    balance=pd.DataFrame(rows)
    balance.to_csv(DEST/'matching_balance.csv',index=False)
    calendar=sorted(panel.TRADEDATE.unique())
    sensitivity=[]
    for label,group in [('Все пары',events),('Расстояние не более 0,5',events[events.distance.le(.5)])]:
        if not len(group): continue
        for block in (20,40):
            stats=bootstrap(group.effect,group.date,calendar,block)
            sensitivity.append(dict(выборка=label,блок=block,пар=stats['n'],дат=stats['dates'],
                                    эффект=stats['mean'],нижняя=stats['low'],верхняя=stats['high']))
    sensitivity=pd.DataFrame(sensitivity)
    sensitivity.to_csv(DEST/'matching_sensitivity.csv',index=False)
    return balance,sensitivity


def plot_event_study(summary,sensitivity):
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    data=summary.sort_values('mean').reset_index(drop=True)
    y=np.arange(len(data))
    axes[0].errorbar(data['mean'],y,xerr=[data['mean']-data.low,data.high-data['mean']],
                     fmt='o',color='#1f5a85',capsize=4)
    axes[0].set_yticks(y,[f"{SECTOR_NAMES[x]} ({n} событий)" for x,n in zip(data.sector,data.n)])
    axes[0].axvline(0,color='gray',ls='--')
    axes[0].set(title='По отраслям: сжатие и контрольные дни',
                xlabel='Разность лог-изменений дисперсии за 10 дней')
    data=sensitivity.reset_index(drop=True)
    y=np.arange(len(data))
    axes[1].errorbar(data.эффект,y,xerr=[data.эффект-data.нижняя,data.верхняя-data.эффект],
                     fmt='o',color='#a05134',capsize=4)
    axes[1].set_yticks(y,[f'{a}; блок {b} дней; n={n}' for a,b,n in zip(data.выборка,data.блок,data.пар)])
    axes[1].axvline(0,color='gray',ls='--')
    axes[1].set(title='Все отрасли: чувствительность к контролю',xlabel='Эффект и 95% интервалы')
    for ax in axes: ax.grid(alpha=.2)
    fig.savefig(DEST/'figures/08_сжатие_проверка_сопоставимости.png',dpi=150,bbox_inches='tight')
    plt.show()


def prior_model_sensitivity(pred,path='notebooks/archive/2026-12-04/sector_predictions_before_ohlc_audit.parquet'):
    before=pd.read_parquet(path)
    common=pred.merge(before[['SECID','TRADEDATE','future_var10','optuna']],on=['SECID','TRADEDATE'],
                      suffixes=('_новая','_старая'),validate='1:1')
    np.testing.assert_allclose(common['future_var10_новая'],common['future_var10_старая'])
    before_loss=loss(common.future_var10_новая,common.optuna_старая)
    after_loss=loss(common.future_var10_новая,common.optuna_новая)
    result=pd.DataFrame([dict(общих_прогнозов=len(common),до=before_loss.mean(),после=after_loss.mean(),
                              разница=(after_loss-before_loss).mean())])
    result.to_csv(DEST/'ohlc_model_sensitivity.csv',index=False)
    return result


def sector_count_graph(panel):
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    per=panel[panel.bw_percentile.notna()].groupby('SECID').agg(
        squeeze=('squeeze_entry','sum'),up=('breakout_up','sum'),down=('breakout_down','sum'))
    per=per.reindex(SECTORS)
    x=np.arange(len(per))
    for delta,col,label,color in [(-.23,'squeeze','Начало сжатия','#d36a2d'),
                                   (0,'up','Пробой верхней полосы','#30936e'),
                                   (.23,'down','Пробой нижней полосы','#9258a8')]:
        axes[0].bar(x+delta,per[col],width=.22,label=label,color=color)
    axes[0].set_xticks(x,[SECTOR_NAMES[k] for k in per.index],rotation=20,ha='right')
    axes[0].set(title='Сигналы на индексах за всю историю',ylabel='Число дней с сигналом')
    axes[0].legend(fontsize=8,loc='upper left')
    values=panel.dropna(subset=['bw_percentile']).pivot(index='TRADEDATE',columns='SECID',values='bw_percentile')
    latest=values.iloc[-1].reindex(SECTORS)
    axes[1].bar([SECTOR_NAMES[k] for k in latest.index],latest*100,color='#3f78a2')
    axes[1].axhline(10,color='#c4533d',ls='--',label='Нижний дециль: порог сжатия')
    axes[1].set(title=f'Ширина относительно своей истории на {values.index[-1]:%d.%m.%Y}',
                ylabel='Процентиль ширины, %',ylim=(0,100))
    axes[1].tick_params(axis='x',rotation=20,labelsize=8)
    axes[1].legend(fontsize=8)
    for ax in axes: ax.grid(axis='y',alpha=.2)
    fig.savefig(DEST/'figures/09_частота_и_сжатие.png',dpi=150,bbox_inches='tight')
    plt.show()
    return per,latest


def pairwise_sectors(events,panel):
    """Прямые различия отраслей, один календарный bootstrap для обеих групп."""
    from itertools import combinations
    from statsmodels.stats.multitest import multipletests
    from .pattern_diagnostics import group_contrast
    dates=pd.Index(sorted(panel.TRADEDATE.unique()))
    rows=[]
    for a,b in combinations(SECTORS,2):
        subset=events[events.sector.isin([a,b])]
        stat=group_contrast(subset,subset.sector.eq(a),dates)
        if stat: rows.append(dict(сектор_1=SECTOR_NAMES[a],сектор_2=SECTOR_NAMES[b],**stat))
    result=pd.DataFrame(rows)
    if len(result): result['q_BH']=multipletests(result.p,method='fdr_bh')[1]
    result.to_csv(DEST/'sector_pairwise_squeeze.csv',index=False)
    return result


def pattern_table(panel):
    """Учёт событий на дневных индексах и описательный возврат к SMA20."""
    rows=[]
    for sec,g in panel.groupby('SECID',sort=False):
        g=g.sort_values('TRADEDATE')
        ready=g.bw_percentile.notna()
        recent=g.end5.notna() & ~g.ohlc_suspect & ready
        walk_up=g.walk_up.eq(1)&~g.walk_up.shift().eq(1)&ready
        walk_down=g.walk_down.eq(1)&~g.walk_down.shift().eq(1)&ready
        reversion_down=pd.Series(False,index=g.index)
        for h in range(1,6):
            reversion_down |= g.CLOSE.shift(-h).ge(g.bb_mid)
        false_up=g.false_up.eq(True)&recent
        false_down=g.false_down.eq(True)&recent
        rows.append(dict(отрасль=SECTOR_NAMES[sec],индекс=sec,пригодных_дней=int(ready.sum()),
                         сжатия=int((g.squeeze_entry&ready).sum()),пробой_вверх=int((g.breakout_up.eq(1)&ready).sum()),
                         пробой_вниз=int((g.breakout_down.eq(1)&ready).sum()),удержание_вверх=int(walk_up.sum()),
                         удержание_вниз=int(walk_down.sum()),ложный_верх=int(false_up.sum()),
                         возврат_после_верхнего=float(g.loc[false_up,'reversion5'].mean()),
                         ложный_низ=int(false_down.sum()),
                         возврат_после_нижнего=float(reversion_down[false_down].mean())))
    result=pd.DataFrame(rows)
    result.to_csv(DEST/'pattern_counts.csv',index=False)
    return result
