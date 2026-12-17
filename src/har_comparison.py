"""Сравнение HAR-подобного Gamma-прогноза при двух схемах обучения."""
import numpy as np
import pandas as pd
from sklearn.linear_model import GammaRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from .pattern_study import OUT
from .research_models import FOLDS,GROUPS,split,bootstrap,loss


def compare(d,ensemble):
    valid=d[d.ML_ELIGIBLE & d.ready].dropna(subset=GROUPS['market']+['future10','direction']).copy()
    output=[]
    dates=sorted(valid.TRADEDATE.unique())
    for start,stop in FOLDS:
        train,test=split(valid,start,stop)
        for scheme in ['расширяющееся окно','последние 252 сессии']:
            past=[day for day in dates if day<pd.Timestamp(start)]
            window=train if scheme=='расширяющееся окно' else train[train.TRADEDATE.ge(past[max(0,len(past)-252)])]
            x=np.log(window[['v1','v5','v20']].clip(lower=1e-8))
            xt=np.log(test[['v1','v5','v20']].clip(lower=1e-8))
            model=make_pipeline(StandardScaler(),GammaRegressor(alpha=.15,max_iter=500))
            pred=model.fit(x,window.future10.clip(lower=1e-12)*10000).predict(xt)/10000
            g=test[['SECID','TRADEDATE','end','SECTOR_CODE','future10']].copy()
            g=g.assign(fold=start,scheme=scheme,prediction=pred)
            output.append(g)
    pred=pd.concat(output,ignore_index=True)
    pred.to_parquet(OUT/'har_schemes.parquet',index=False)
    rows=[]
    for (fold,scheme),g in pred.groupby(['fold','scheme']):
        rows.append(dict(fold=fold,scheme=scheme,n=len(g),qlike=loss(g.future10,g.prediction).mean()))
    metrics=pd.DataFrame(rows)
    metrics.to_csv(OUT/'har_schemes_metrics.csv',index=False)
    comparisons=[]
    for scheme,g in pred.query("fold=='2026-01'").groupby('scheme'):
        joined=g.merge(ensemble[['SECID','TRADEDATE','ensemble']],on=['SECID','TRADEDATE'],validate='1:1')
        diff=loss(joined.future10,joined.prediction)-loss(joined.future10,joined.ensemble)
        comparisons.append(dict(scheme=scheme,**bootstrap(diff,joined.TRADEDATE,sorted(joined.TRADEDATE.unique()))))
    comp=pd.DataFrame(comparisons)
    comp.to_csv(OUT/'har_schemes_comparison.csv',index=False)
    return pred,metrics,comp
