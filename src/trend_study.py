"""Дневные сигналы индексов. Последующие исходы добавляются отдельно."""
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from .volatility_forecast import forecast_frame
from .band_experiment import partitions, fit_forecasts, RISK, BANDS
from .research_models import FOLDS, bootstrap, loss

KEY = ['TRADEDATE','SECID']
REG = ['Бычий','Медвежий','Флэт','Смешанный']
EXTRA = ['adx_before','di_diff','slope','gap','angle','strength','prior_quiet'] + REG


def smooth(s):
    # Рекурсия Уайлдера с начальным средним по 14 значениям, сброс на пропусках.
    out = []
    seed = []
    prev = np.nan
    for v in s:
        if not np.isfinite(v):
            seed, prev = [], np.nan
        elif np.isnan(prev):
            seed.append(v)
            if len(seed) == 14:
                prev = np.mean(seed)
        else:
            prev += (v-prev)/14
        out.append(prev)
    return pd.Series(out,index=s.index)


def signals(g):
    g = g.sort_values('TRADEDATE').copy()
    c = g.CLOSE
    h,l = g.HIGH.mask(g.ohlc_suspect),g.LOW.mask(g.ohlc_suspect)
    u,d = h.diff(),-l.diff()
    valid = u.notna() & d.notna()
    tr = pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1,skipna=False)
    atr = smooth(tr).replace(0,np.nan)
    plus,minus = [100*smooth(x.where((x>y)&(x>0),0).where(valid))/atr for x,y in [(u,d),(d,u)]]
    adx = smooth(100*(plus-minus).abs()/(plus+minus).replace(0,np.nan))
    g['sma50'] = c.rolling(50).mean()
    g['adx_before'] = adx.shift()
    g['di_diff'] = (plus-minus).shift()
    scale = atr.shift()
    g['slope'] = g.bb_mid.diff(5).shift()/5/scale
    g['gap'] = (g.bb_mid-g.sma50).shift()/scale
    strong = g.adx_before.ge(25)
    ready = g[['adx_before','di_diff','gap','slope']].notna().all(axis=1)
    g['regime'] = pd.Series(np.select([
        strong & (g.di_diff>0)&(g.gap>0)&(g.slope>0),
        strong & (g.di_diff<0)&(g.gap<0)&(g.slope<0),g.adx_before.lt(20)],
        REG[:3],default=REG[3]),index=g.index).where(ready)
    for r in REG:
        g[r] = g.regime.eq(r).astype(float).where(ready)
    g['side'] = g.breakout_up-g.breakout_down
    band = g.bb_upper.where(g.side>0,g.bb_lower)
    delta = g.bb_upper.diff().where(g.side>0,g.bb_lower.diff())
    degrees = np.degrees((np.arctan(c.diff()/scale)-np.arctan(delta/scale)).abs())
    g['angle'] = np.minimum(degrees,180-degrees).where(g.side.ne(0),0.)
    g['strength'] = g.side*(c-band)/scale
    g['prior_quiet'] = g['squeeze'].astype(float).shift().rolling(5).max()
    return g


def build(panel):
    parts = []
    for _,g in panel.groupby('SECID'):
        g = g.sort_values('TRADEDATE')
        full = signals(g)
        for k in (350,550,700):
            pd.testing.assert_frame_equal(full.iloc[:k][EXTRA+['side']],signals(g.iloc[:k])[EXTRA+['side']])
        parts.append(full)
    return pd.concat(parts,ignore_index=True)


def experiment(panel, test, dest):
    frame = forecast_frame(panel).merge(panel[KEY+EXTRA],on=KEY,validate='1:1')
    folds,audit = partitions(frame)
    assert frame.groupby('TRADEDATE').SECID.nunique().eq(5).all()
    outputs = [frame.loc[v,KEY+['future_var10']].assign(fold=start)
               for (start,_),(_,v) in zip(FOLDS,folds)]
    timings = fit_forecasts(frame,{'trend':RISK+BANDS+EXTRA},folds,outputs,dest,60)
    pd.DataFrame(timings).query("model == 'trend'").to_csv(dest/"fit_timings.csv",index=False)
    final = outputs[-1].merge(test[KEY+['bands','risk','ohlc']],on=KEY,validate='1:1')
    assert len(final)==len(test)==len(outputs[-1])
    final.to_parquet(dest/'predictions.parquet',index=False)
    audit.to_csv(dest/'folds.csv',index=False)
    rows=[]
    for name,g in [('Все',final),*final.groupby('SECID')]:
        errors={n:loss(g.future_var10,g[n]) for n in ['risk','bands','ohlc','trend']}
        b=bootstrap(errors['trend']-errors['bands'],g.TRADEDATE,sorted(g.TRADEDATE.unique()))
        rows.append(dict(Индекс=name,**{n:e.mean() for n,e in errors.items()},**b))
    result=pd.DataFrame(rows)
    result['q']=multipletests(result.p,method='fdr_by')[1]
    result.to_csv(dest/'comparison.csv',index=False)
    return result


def contrasts(e,calendar):
    n=len(calendar)
    rng=np.random.default_rng(42)
    idx=((rng.integers(n,size=(2000,(n+19)//20,1))+np.arange(20))%n).reshape(2000,-1)[:,:n]
    rows=[]
    for title,x,y,metric in [
        ('По тренду минус против',e.context.eq('По тренду'),e.context.eq('Против тренда'),'r10'),
        ('Флэт минус по тренду · возврат, п.п.',e.context.eq('Флэт'),e.context.eq('По тренду'),'return5'),
        ('Угол ≥30° минус <30°',e.angle>=30,e.angle<30,'r10'),
        ('Было сжатие минус не было',e.prior_quiet==1,e.prior_quiet==0,'r10'),
        ('Участие >50% минус ≤50%',e.share>50,e.share<=50,'r10')]:
        def means(mask):
            a=e[mask].groupby('TRADEDATE')[metric].agg(['sum','count']).reindex(calendar,fill_value=0).to_numpy()[idx].sum(axis=1)
            return a[:,0]/np.where(a[:,1]>0,a[:,1],np.nan)
        delta=e.loc[x,metric].mean()-e.loc[y,metric].mean()
        sample=means(x)-means(y)
        sample=sample[np.isfinite(sample)]
        lo,hi=np.quantile(sample,[.025,.975])
        prob=(1+(abs(sample-delta)>=abs(delta)).sum())/(1+len(sample))
        rows.append([title,x.sum(),y.sum(),delta,lo,hi,prob])
    result=pd.DataFrame(rows,columns=['Сравнение','N1','N2','Разность','Низ','Верх','p'])
    result['q BY']=multipletests(result.p,method='fdr_by')[1]
    return result
