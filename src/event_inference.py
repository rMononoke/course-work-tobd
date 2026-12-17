"""Сопоставление событий с контрольными наблюдениями и анализ чувствительности."""
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from .pattern_study import OUT
from .research_models import bootstrap

COV=['log_v20','log_rvi','scaled_trend']


def matched_study(d):
    panel=d.loc[d.ready & d.ML_ELIGIBLE].copy()
    panel['log_v20']=np.log(panel.v20)
    panel['log_rvi']=np.log(panel.RVI_CLOSE)
    panel['scaled_trend']=panel.trend5/np.sqrt(5*panel.v20)
    panel=panel.replace([np.inf,-np.inf],np.nan).dropna(subset=COV)
    by_day={k:g for k,g in panel.groupby(['TRADEDATE','SECTOR_CODE'])}
    dates=pd.Index(sorted(d.TRADEDATE.unique()))
    rows=[]
    for _,g in panel.groupby(['SECID','SEGMENT_ID']):
        last=-100
        for row in g[g.entry].itertuples():
            if row.CONTIGUOUS_BARS-last<=20: continue
            last=row.CONTIGUOUS_BARS
            age=row.CONTIGUOUS_BARS-g.CONTIGUOUS_BARS
            temporal=g[age.between(21,120)]
            peer=by_day[row.TRADEDATE,row.SECTOR_CODE]
            for design,candidates in [('issuer_history',temporal),('sector_same_date',peer[peer.SECID.ne(row.SECID)])]:
                pool=candidates.loc[~candidates['squeeze']]
                if pool.empty: continue
                # Фиксированные единицы расстояния: множители около 1.65 и 1.28, одна нормированная доходность.
                delta=(pool[COV]-[row.log_v20,row.log_rvi,row.scaled_trend])/[.5,.25,1.]
                ix=delta.pow(2).sum(axis=1).idxmin()
                control=pool.loc[ix]
                for h in (5,10,20):
                    v=getattr(row,f'future{h}')
                    cv=control[f'future{h}']
                    if not (v>0 and cv>0): continue
                    rows.append(dict(design=design,SECID=row.SECID,sector=row.SECTOR_CODE,date=row.TRADEDATE,
                                     control_date=control.TRADEDATE,control_id=control.SECID,h=h,
                                     distance=float(np.sqrt((delta.loc[ix]**2).sum())),shock10=max(row.shock_window,control.shock_window),
                                     event_v=v,control_v=cv,abs_diff=v-cv,
                                     effect=np.log(v/row.v20)-np.log(cv/control.v20),
                                     amplitude10=abs(row.trade_ret)-abs(control.trade_ret),
                                     impulse10=int(row.direction!=0)-int(control.direction!=0),
                                     **{k:getattr(row,k) for k in COV},**{'control_'+k:control[k] for k in COV}))
    pairs=pd.DataFrame(rows)
    pairs.to_parquet(OUT/'matched_pairs.parquet',index=False)
    estimates,balance=[],[]
    def add(g,design,subset,h,outcome,block=20):
        if not g.empty:
            estimates.append(dict(design=design,subset=subset,h=h,outcome=outcome,block=block,
                                  **bootstrap(g[outcome],g.date,dates,block)))
    for (design,h),g in pairs.groupby(['design','h']):
        add(g,design,'all',h,'effect')
        add(g,design,'all',h,'abs_diff')
        if h!=10: continue
        add(g,design,'all',h,'effect',40)
        add(g[g.shock10.eq(0)],design,'without_gap',h,'effect')
        add(g[g.distance.le(1)],design,'distance_le_1',h,'effect')
        for col in ['amplitude10','impulse10']:
            add(g,design,'all',h,col)
        for sector,part in g.groupby('sector'):
            add(part,design,sector,h,'effect')
        for name,part in [('all',g),('distance_le_1',g[g.distance.le(1)])]:
            for col in COV:
                a,b=part[col],part['control_'+col]
                sd=np.sqrt((a.var()+b.var())/2)
                balance.append(dict(design=design,subset=name,covariate=col,pairs=len(part),
                                    mean_distance=part.distance.mean(),smd=(a.mean()-b.mean())/sd if sd else 0))
    estimates=pd.DataFrame(estimates)
    primary=estimates.eval("design=='issuer_history' and subset=='all' and h==10 and outcome=='effect' and block==20")
    estimates.loc[~primary,'q_BH']=false_discovery_control(estimates.loc[~primary,'p'])
    balance=pd.DataFrame(balance)
    estimates.to_csv(OUT/'event_inference.csv',index=False)
    balance.to_csv(OUT/'match_balance.csv',index=False)
    return pairs,estimates,balance


def diagnostic_returns(d):
    rows=[]
    for (sec,seg),g in d.groupby(['SECID','SEGMENT_ID']):
        end=pd.Timestamp.min
        for r in g[g.ML_ELIGIBLE & g.ready & g.breakout.eq(1) & g.future10.notna()].itertuples():
            if r.TRADEDATE<end: continue
            end=r.end
            rows.append(dict(SECID=sec,date=r.TRADEDATE,end=end,sector=r.SECTOR_CODE,gross=r.trade_ret,
                             shock=r.shock_window))
    trades=pd.DataFrame(rows)
    trades.to_parquet(OUT/'long_diagnostics.parquet',index=False)
    final=trades[trades.date.ge('2026-01-01')]
    dates=pd.Index(sorted(d.loc[d.TRADEDATE.ge('2026-01-01'),'TRADEDATE'].unique()))
    return pd.DataFrame([dict(round_trip_bps=cost,**bootstrap(final.gross-cost/10000,final.date,dates))
                         for cost in [0,10,30,50]])
