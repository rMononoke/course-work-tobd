"""Подбор моделей на последовательных кварталах, контроль прогнозных ошибок."""
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                             log_loss, roc_auc_score, silhouette_score)
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from scipy.stats import false_discovery_control

from .pattern_study import BASE, BB, CONTEXT, OUT

FOLDS = [('2025-04','2025-07'), ('2025-07','2025-10'), ('2025-10','2026-01'),
         ('2026-01','2026-11-27')]
SHAPE = ['bw_std', 'ema_slope', 'rel_volume', 'squeeze', 'breakout']
GROUPS = {'history': BASE, 'bands': BASE + BB + SHAPE,
          'market': BASE + BB + SHAPE + CONTEXT + ['NEWS_COUNT_DAILY_LAG1']}


def enrich(d):
    groups = d.groupby(['SECID', 'SEGMENT_ID'], sort=False)
    d = d.copy()
    d['bw_std'] = groups.bw.transform(lambda x: x.rolling(20).std())
    d['ema_slope'] = groups.CLOSE.transform(lambda x: x.ewm(span=20, adjust=False).mean().pct_change(5))
    d['rel_volume'] = d.VOLUME / groups.VOLUME.transform(lambda x: x.shift().rolling(20).mean()).replace(0, np.nan)
    d['shock_window'] = groups.IS_GAP_DOWN_SHOCK.transform(lambda x: x.rolling(11).max().shift(-10))
    d['trade_ret'] = groups.CLOSE.shift(-10) / groups.OPEN.shift(-1) - 1
    d['trend5'] = groups.CLOSE.pct_change(5)
    d['barrier_win'] = (d.breakout*d.barrier_side).eq(1).astype(int).where(d.barrier_side.notna())
    return d


def split(d,start,stop):
    train=d.loc[d.end.lt(pd.Timestamp(start))]
    test=d.loc[d.TRADEDATE.ge(pd.Timestamp(start)) & d.end.lt(pd.Timestamp(stop))]
    assert train.end.max()<test.TRADEDATE.min() and test.end.max()<pd.Timestamp(stop)
    return train,test


def loss(y,p):
    r=np.maximum(y,1e-14)/np.maximum(p,1e-14)
    return r-np.log(r)-1


def fit_predict(train,test,task,group,leaves,iterations):
    cols=GROUPS[group]
    args=dict(max_iter=iterations,max_leaf_nodes=leaves,min_samples_leaf=55,
              learning_rate=.045,l2_regularization=2,early_stopping=False,random_state=42)
    if task=='variance':
        # Относительный риск на масштабе, известном до прогноза.
        scale=lambda g: (.5*g.v5+.5*g.v20).clip(lower=1e-7)
        model=HistGradientBoostingRegressor(loss='poisson',**args)
        y=train.future10/scale(train)
    else:
        model=HistGradientBoostingClassifier(**args)
        y=train[task]
    begin=perf_counter()
    model.fit(train[cols],y)
    fit_s=perf_counter()-begin
    begin=perf_counter()
    pred=model.predict(test[cols])*scale(test) if task=='variance' else model.predict_proba(test[cols])
    return np.asarray(pred),fit_s,perf_counter()-begin


def supervised(d):
    valid=d.loc[d.ready & d.ML_ELIGIBLE].dropna(subset=['end','future10','direction']+GROUPS['market'])
    trials,outputs,folds=[],[],[]
    for task in ('variance','direction','barrier_win'):
        panel=valid.dropna(subset=['barrier_win']) if task=='barrier_win' else valid
        params=list(product(GROUPS,[7,15,23,31],[120,300,600]))
        for start,stop in FOLDS:
            train,test=split(panel,start,stop)
            folds.append(dict(task=task,fold=start,train=len(train),test=len(test),dates=test.TRADEDATE.nunique(),
                              last_train_label=train.end.max(),first_test=test.TRADEDATE.min(),last_test_label=test.end.max()))
            final=start==FOLDS[-1][0]
            if final:
                prior=pd.DataFrame(trials).query('task==@task')
                best=prior.groupby(['group','leaves','iterations']).criterion.mean().idxmin()
                params=[best]
            for group,leaves,it in params:
                pred,fit_s,predict_s=fit_predict(train,test,task,group,leaves,it)
                target=test.future10 if task=='variance' else test[task]
                classes=[-1,0,1] if task=='direction' else [0,1]
                criterion=loss(target,pred).mean() if task=='variance' else log_loss(target,pred,labels=classes)
                trials.append(dict(task=task,fold=start,group=group,leaves=leaves,iterations=it,
                                   criterion=criterion,fit_s=fit_s,predict_s=predict_s))
                tab=test[['SECID','TRADEDATE','SECTOR_CODE','end','future10','direction','barrier_win','trade_ret','breakout','shock_window']].copy()
                tab=tab.assign(task=task,fold=start,group=group,leaves=leaves,iterations=it)
                if task=='variance':
                    tab['estimate']=pred
                else:
                    for col,probs in zip(classes,pred.T):
                        tab['p'+str(col)]=probs
                    tab['estimate']=np.asarray(classes)[pred.argmax(axis=1)]
                    freq=train[task].value_counts(normalize=True)
                    tab['null_nll']=-np.log(target.map(freq))
                outputs.append(tab)
    predictions=pd.concat(outputs,ignore_index=True)
    records=pd.DataFrame(trials)
    records.to_csv(OUT/'search.csv',index=False)
    pd.DataFrame(folds).to_csv(OUT/'folds.csv',index=False)
    predictions.to_parquet(OUT/'candidate_predictions.parquet',index=False)
    return records,predictions


def bootstrap(values,dates,calendar,block=20):
    table=pd.DataFrame({'y':np.asarray(values),'date':np.asarray(dates)}).dropna()
    daily=table.groupby('date').y.agg(['sum','count']).reindex(calendar,fill_value=0).to_numpy()
    n=len(daily)
    rng=np.random.default_rng(42)
    starts=rng.integers(n,size=(2000,int(np.ceil(n/block)),1))
    take=((starts+np.arange(block))%n).reshape(2000,-1)[:,:n]
    sums=daily[take].sum(axis=1)
    means=sums[:,0]/np.where(sums[:,1]>0,sums[:,1],np.nan)
    means=means[np.isfinite(means)]
    avg=table.y.mean()
    lo,hi=np.quantile(means,[.025,.975])
    p=(1+np.sum(abs(means-avg)>=abs(avg)))/(1+len(means))
    return dict(n=len(table),dates=table.date.nunique(),mean=avg,low=lo,high=hi,p=p)


def audit_predictions(candidates,baselines):
    final=candidates.query("fold=='2026-01'").copy()
    market_dates=sorted(final.TRADEDATE.unique())
    rows,classes,calibration=[],[],[]
    for task,g in final.groupby('task'):
        if task=='variance':
            for name,b in baselines.query("fold=='2026-01' and task=='variance'").groupby('model'):
                paired=g.merge(b[['SECID','TRADEDATE','prediction']],on=['SECID','TRADEDATE'],validate='1:1').dropna(subset=['prediction'])
                diff=loss(paired.future10,paired.estimate)-loss(paired.future10,paired.prediction)
                rows.append(dict(task=task,reference=name,**bootstrap(diff,paired.TRADEDATE,market_dates)))
            continue
        labels=[-1,0,1] if task=='direction' else [0,1]
        prob=g[['p'+str(c) for c in labels]].to_numpy()
        observed=g[task].to_numpy()
        ix=np.searchsorted(labels,observed)
        nll=-np.log(prob[np.arange(len(g)),ix].clip(1e-15,1))
        rows.append(dict(task=task,reference='train-prior',**bootstrap(nll-g.null_nll,g.TRADEDATE,market_dates)))
        for j,c in enumerate(labels):
            truth=observed==c
            classes.append(dict(task=task,label=c,n=len(g),prevalence=truth.mean(),average_precision=average_precision_score(truth,prob[:,j]),
                                roc_auc=roc_auc_score(truth,prob[:,j]),brier=np.mean((truth-prob[:,j])**2),
                                logloss=nll.mean(),balanced_accuracy=balanced_accuracy_score(observed,g.estimate),
                                macro_f1=f1_score(observed,g.estimate,average='macro')))
            bins=pd.DataFrame({'bin':pd.cut(prob[:,j],np.linspace(0,1,11),include_lowest=True),'forecast':prob[:,j],'observed':truth})
            out=bins.groupby('bin',observed=True).agg(n=('observed','size'),frequency=('observed','mean'),probability=('forecast','mean')).reset_index()
            calibration.append(out.assign(task=task,label=c))
    contrasts=pd.DataFrame(rows)
    contrasts['q_BH']=false_discovery_control(contrasts.p)
    class_metrics=pd.DataFrame(classes)
    reliability=pd.concat(calibration,ignore_index=True)
    for name,table in [('contrasts',contrasts),('class_metrics',class_metrics),('calibration',reliability)]:
        table.to_csv(OUT/(name+'.csv'),index=False)
    return contrasts,class_metrics,reliability


def regimes(d):
    """Gaussian HMM для дневной доходности IMOEX, смена среднего и дисперсии."""
    market=d.groupby('TRADEDATE',sort=True)[['IMOEX_RET_1D','RVI_CLOSE']].first().dropna()
    outputs,criteria=[],[]
    for start,stop in FOLDS:
        prefix=market[market.index<pd.Timestamp(stop)]
        train=prefix[prefix.index<pd.Timestamp(start)]
        test=prefix[prefix.index>=pd.Timestamp(start)]
        y=100*train.IMOEX_RET_1D.to_numpy()
        fits=[]
        kfits=[]
        for k in (2,3):
            estimator=MarkovRegression(y,k_regimes=k,trend='c',switching_variance=True)
            result=estimator.fit(maxiter=250,disp=False)
            diag=dict(fold=start,k=k,bic=result.bic,converged=result.mle_retvals['converged'])
            if diag['converged'] and np.isfinite(result.bic):
                fits.append((result.bic,k,result.params))
            km=make_pipeline(StandardScaler(),KMeans(k,n_init=20,random_state=42)).fit(train)
            sil=silhouette_score(km[0].transform(train),km[-1].labels_)
            criteria.append(dict(**diag,silhouette=sil))
            kfits.append((sil,km))
        if not fits:
            raise RuntimeError(f'HMM failed to converge in {start}')
        _,k,params=min(fits,key=lambda x:x[0])
        full=MarkovRegression(100*prefix.IMOEX_RET_1D.to_numpy(),k_regimes=k,trend='c',switching_variance=True)
        posterior=full.filter(params).filtered_marginal_probabilities
        order=np.argsort(params[-k:])
        ranked=posterior[:,order]
        # Независимая проверка фильтра на укороченной последовательности.
        cut=len(train)+5
        partial=MarkovRegression(100*prefix.IMOEX_RET_1D.iloc[:cut].to_numpy(),k_regimes=k,trend='c',switching_variance=True)
        np.testing.assert_allclose(partial.filter(params).filtered_marginal_probabilities,posterior[:cut],atol=1e-10)
        km=max(kfits,key=lambda x:x[0])[1]
        labels=np.argsort(np.argsort(km[-1].cluster_centers_[:,1]))
        outputs.append(test.assign(hmm=ranked[len(train):].argmax(axis=1),stress_probability=ranked[len(train):,-1],
                                   kmeans=labels[km.predict(test)],fold=start,hmm_k=k).reset_index())
    result=pd.concat(outputs)
    result.to_parquet(OUT/'regimes.parquet',index=False)
    pd.DataFrame(criteria).to_csv(OUT/'regime_selection.csv',index=False)
    return result
