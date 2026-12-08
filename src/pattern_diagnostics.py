"""Дополнительные проверки гетерогенности и объяснение прогноза на прошлых кварталах."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from sklearn.ensemble import HistGradientBoostingRegressor
from .pattern_study import OUT
from .research_models import FOLDS,GROUPS,split,loss


def group_contrast(frame, group, dates):
    """Разность средних двух групп. Один набор календарных блоков для обеих групп."""
    z=frame.assign(group=group).dropna(subset=['group'])
    totals=[]
    for side in [True,False]:
        sample=z[z.group.eq(side)]
        totals.append(sample.groupby('date').effect.agg(['sum','count']).reindex(dates,fill_value=0).to_numpy())
    a,b=totals
    if a[:,1].sum()==0 or b[:,1].sum()==0: return {}
    n=len(dates)
    idx=(np.random.default_rng(42).integers(n,size=(2000,(n+19)//20,1))+np.arange(20))%n
    take=idx.reshape(2000,-1)[:,:n]
    def average(x):
        sums=x[take].sum(axis=1)
        return sums[:,0]/np.where(sums[:,1]>0,sums[:,1],np.nan)
    dif=average(a)-average(b)
    dif=dif[np.isfinite(dif)]
    estimate=a[:,0].sum()/a[:,1].sum()-b[:,0].sum()/b[:,1].sum()
    lo,hi=np.quantile(dif,[.025,.975])
    return dict(n1=a[:,1].sum(),n0=b[:,1].sum(),effect=estimate,low=lo,high=hi,
                p=(1+(abs(dif-estimate)>=abs(estimate)).sum())/(1+len(dif)))


def interactions(d,pairs):
    dates=pd.Index(sorted(d.TRADEDATE.unique()))
    market=d.groupby('TRADEDATE')[['USD_RUB_LAG1D','KEY_RATE_PCT_LAG1D','BR_FUT_RET_1D_LAG1D']].first()
    market['rate_move']=market.KEY_RATE_PCT_LAG1D.diff(5).abs()
    market['fx_move']=market.USD_RUB_LAG1D.pct_change(fill_method=None).abs()
    market['brent_move']=market.BR_FUT_RET_1D_LAG1D.abs()
    for col in ['fx_move','brent_move']:
        s=market[col]
        threshold=s.shift().rolling(120,min_periods=90).quantile(.8)
        market[col]=s.gt(threshold).astype(float).where(s.notna() & threshold.notna())
    market['rate_move']=market.rate_move.gt(0).astype(float).where(market.rate_move.notna())
    for col in ['fx_move','brent_move']:
        for lag in (1,2,3):
            market[f'{col}_{lag}']=market[col].shift(lag-1)
    g=pairs.query("design=='issuer_history' and h==10").merge(market,left_on='date',right_index=True,validate='m:1')
    rows=[]
    for a,b in combinations(sorted(g.sector.unique()),2):
        part=g[g.sector.isin([a,b])]
        rows.append(dict(family='sector',contrast=f'{a} / {b}',**group_contrast(part,part.sector.eq(a),dates)))
    for col in ['rate_move']+[f'{c}_{l}' for c in ['fx_move','brent_move'] for l in [1,2,3]]:
        part=g.dropna(subset=[col])
        rows.append(dict(family='macro',contrast=col,**group_contrast(part,part[col],dates)))
    table=pd.DataFrame(rows)
    table['q_BH']=table.groupby('family').p.transform(false_discovery_control)
    table.to_csv(OUT/'interactions.csv',index=False)
    return table


def permutation_audit(d,search):
    chosen=search.query("fold=='2026-01' and task=='variance'").iloc[0]
    cols=GROUPS[chosen['group']]
    panel=d[d.ML_ELIGIBLE & d.ready].dropna(subset=GROUPS['market']+['future10','direction'])
    rng=np.random.default_rng(42)
    rows=[]
    for start,stop in FOLDS[:-1]:
        tr,te=split(panel,start,stop)
        scale=lambda g:(.5*g.v5+.5*g.v20).clip(lower=1e-7)
        model=HistGradientBoostingRegressor(loss='poisson',max_iter=int(chosen.iterations),max_leaf_nodes=int(chosen.leaves),
              min_samples_leaf=55,learning_rate=.045,l2_regularization=2,early_stopping=False,random_state=42)
        model.fit(tr[cols],tr.future10/scale(tr))
        base=loss(te.future10,model.predict(te[cols])*scale(te)).mean()
        X=te[cols].reset_index(drop=True)
        for block,features in [('history',['v1','v5','v20']),('band_geometry',['pct','bw','bw_change','bw_std','width_atr']),
                               ('signals',['squeeze','breakout','walk','w','m']),('context',GROUPS['market'][len(GROUPS['bands']):])]:
            keep=[f for f in features if f in cols]
            if not keep: continue
            for r in range(5):
                xp=X.copy()
                for ix in te.reset_index(drop=True).groupby('SECID').indices.values():
                    # Одинаковый сдвиг для всех признаков группы внутри бумаги.
                    perm=np.roll(ix,rng.integers(1,max(2,len(ix))))
                    xp.loc[ix,keep]=X.loc[perm,keep].to_numpy()
                delta=loss(te.future10,model.predict(xp)*scale(te)).mean()-base
                rows.append(dict(fold=start,feature_group=block,repeat=r,delta_qlike=delta))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'permutation.csv',index=False)
    return result
