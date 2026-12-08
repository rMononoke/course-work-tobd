"""Дневные состояния пяти отраслевых индексов и их последующий риск."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import optuna
import joblib
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import GammaRegressor
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from .config import SECTOR_NAMES
from .research_models import FOLDS, bootstrap, loss
from .pattern_study import OUT

DEST=OUT/'sector_indices'
SECTORS=list(SECTOR_NAMES)
FEATURES=['v1','v5','v20','bw','pct','bw_delta','squeeze','breakout_up','breakout_down',
          'walk_up','walk_down','atr_pct','rsi','value_ratio','market_ret','rvi','rate','cny','usdrub','rgbi','brent_rub','gold']
SECTOR_FLAGS=[f'sector_{sec}' for sec in SECTORS]
FEATURES += SECTOR_FLAGS
STATE_COLS=[f'{sec}_{name}' for sec in SECTORS for name in ['bw_percentile','pct','ret5']]
FEATURES += STATE_COLS
optuna.logging.set_verbosity(optuna.logging.WARNING)


def prepare_indices(path='data/raw/sector_indices.parquet',master='data/processed/unified_daily.parquet'):
    raw=pd.read_parquet(path).copy()
    raw.TRADEDATE=pd.to_datetime(raw.TRADEDATE)
    raw=raw[raw.SECID.isin(SECTORS)].sort_values(['SECID','TRADEDATE']).reset_index(drop=True)
    if raw.duplicated(['SECID','TRADEDATE']).any(): raise ValueError('Повторная дата индекса')
    for col in ['CLOSE','OPEN','HIGH','LOW','VALUE']:
        raw[col]=pd.to_numeric(raw[col],errors='coerce')
    pivot=raw.pivot(index='TRADEDATE',columns='SECID',values='CLOSE')
    if set(pivot.columns)!=set(SECTORS) or pivot.isna().any().any():
        raise ValueError('Неполный календарь отраслевых индексов')
    def features(group):
        g=group.copy()
        close=g.CLOSE
        # Разные методики закрытия и дневного экстремума требуют проверки.
        # Не исправляем исходные значения догадкой.
        g['ohlc_suspect']=(g.HIGH.lt(g[['OPEN','CLOSE','LOW']].max(axis=1)) |
                           g.LOW.gt(g[['OPEN','CLOSE','HIGH']].min(axis=1)) |
                           g[['OPEN','HIGH','LOW','CLOSE']].isna().any(axis=1))
        ma=close.rolling(20).mean()
        std=close.rolling(20).std(ddof=0)
        g['bb_mid']=ma
        g['bb_upper']=ma+2*std
        g['bb_lower']=ma-2*std
        g['bw']=(g.bb_upper-g.bb_lower)/ma
        g['pct']=(close-g.bb_lower)/(g.bb_upper-g.bb_lower).replace(0,np.nan)
        threshold=g.bw.shift().rolling(120).quantile(.10)
        g['bw_percentile']=g.bw.rolling(121).apply(lambda x:(x[:-1]<=x[-1]).mean(),raw=True)
        g['squeeze']=g.bw.le(threshold).where(threshold.notna())
        g['squeeze_entry']=g['squeeze'].eq(True)&~g['squeeze'].shift().eq(True)
        g['breakout_up']=(g.pct.gt(1)&g.pct.shift().le(1)).astype(int)
        g['breakout_down']=(g.pct.lt(0)&g.pct.shift().ge(0)).astype(int)
        g['walk_up']=(g.pct.rolling(3).min()>.8).astype(int)
        g['walk_down']=(g.pct.rolling(3).max()<.2).astype(int)
        # На момент закрытия t известна вчерашняя полоса и текущие OHLC.
        g['false_up']=((close.shift()<=g.bb_upper.shift())&(g.HIGH>g.bb_upper.shift())&(close<g.bb_upper.shift())).where(~g.ohlc_suspect)
        g['false_down']=((close.shift()>=g.bb_lower.shift())&(g.LOW<g.bb_lower.shift())&(close>g.bb_lower.shift())).where(~g.ohlc_suspect)
        r=np.log(close).diff()
        g['ret1']=r
        g['ret5']=np.log(close/close.shift(5))
        g['rel20']=np.log(close/close.shift(20))
        for n in (1,5,20): g[f'v{n}']=r.pow(2).rolling(n).mean()
        g['bw_delta']=g.bw.diff(5)
        true_range=pd.concat([(g.HIGH-g.LOW),(g.HIGH-close.shift()).abs(),(g.LOW-close.shift()).abs()],axis=1).max(axis=1)
        g['atr_pct']=true_range.where(~g.ohlc_suspect).rolling(14,min_periods=14).mean()/close
        gain=close.diff().clip(lower=0).rolling(14).sum()
        loss14=(-close.diff().clip(upper=0)).rolling(14).sum()
        g['rsi']=100*gain/(gain+loss14).replace(0,np.nan)
        g['value_ratio']=g.VALUE/g.VALUE.shift().rolling(20).mean().replace(0,np.nan)
        day_range=(g.HIGH-g.LOW).replace(0,np.nan)
        g['upper_wick_share']=((g.HIGH-g[['OPEN','CLOSE']].max(axis=1))/day_range).where(~g.ohlc_suspect)
        # 50% верхней тени и 1,5 обычного оборота — проверяемое проектное правило.
        g['false_up_strong']=(g.false_up.eq(True) & g.upper_wick_share.ge(.5) & g.value_ratio.ge(1.5)).where(~g.ohlc_suspect)
        for h in (5,10,20):
            g[f'future_var{h}']=r.pow(2).rolling(h).mean().shift(-h)
            g[f'future_ret{h}']=np.log(close.shift(-h)/close)
            g[f'end{h}']=g.TRADEDATE.shift(-h)
        # Возврат к средней линии, известной на день события: дальнейшие дни.
        g['reversion5']=(close.shift(-1).le(g.bb_mid)|close.shift(-2).le(g.bb_mid)|
                         close.shift(-3).le(g.bb_mid)|close.shift(-4).le(g.bb_mid)|
                         close.shift(-5).le(g.bb_mid)).where(g.end5.notna())
        return g
    panel=pd.concat([features(g) for _,g in raw.groupby('SECID',sort=False)],ignore_index=True)
    market=pd.read_parquet(master,columns=['TRADEDATE','IMOEX_RET_1D','RVI_CLOSE',
       'KEY_RATE_PCT_LAG1D','CNY_RUB_LAG1D','USD_RUB_LAG1D','RGBI_CLOSE_LAG1D',
       'BRENT_RUB_LAG1D','CBR_GOLD_RUB_LAG1D'])
    market.TRADEDATE=pd.to_datetime(market.TRADEDATE)
    # Рыночные факторы одинаковы для всех акций на одной дате.
    for col in market.columns.drop('TRADEDATE'):
        if (market.groupby('TRADEDATE')[col].nunique(dropna=True)>1).any():
            raise ValueError(f'Несогласованные значения фактора {col}')
    market=market.groupby('TRADEDATE',as_index=False).first().rename(columns={
        'IMOEX_RET_1D':'market_ret','RVI_CLOSE':'rvi','KEY_RATE_PCT_LAG1D':'rate',
        'CNY_RUB_LAG1D':'cny','USD_RUB_LAG1D':'usdrub','RGBI_CLOSE_LAG1D':'rgbi',
        'BRENT_RUB_LAG1D':'brent_rub','CBR_GOLD_RUB_LAG1D':'gold'})
    panel=panel.merge(market,on='TRADEDATE',validate='m:1')
    for sec in SECTORS:
        panel[f'sector_{sec}']=(panel.SECID==sec).astype(int)
    # Относительное движение вместо отношения двух ненормированных уровней индексов.
    avg=panel.groupby('TRADEDATE').rel20.transform('mean')
    panel['relative20']=panel.rel20-avg
    joint=panel.pivot(index='TRADEDATE',columns='SECID',values=['bw_percentile','pct','ret5'])
    joint.columns=[f'{sec}_{field}' for field,sec in joint.columns]
    panel=panel.merge(joint.reset_index(),on='TRADEDATE',validate='m:1')
    return panel


def joint_states(panel):
    daily=panel.pivot(index='TRADEDATE',columns='SECID',values=['bw_percentile','pct','ret5'])
    daily.columns=[f'{sector}_{field}' for field,sector in daily.columns]
    daily=daily.reindex(columns=STATE_COLS).dropna()
    outputs=[]; diagnostics=[]
    for start,stop in FOLDS:
        train=daily.loc[daily.index<pd.Timestamp(start)]
        test=daily.loc[(daily.index>=pd.Timestamp(start))&(daily.index<pd.Timestamp(stop))]
        if len(train)<50 or len(test)<1: continue
        normal=StandardScaler().fit(train)
        x=normal.transform(train); y=normal.transform(test)
        candidates=[]
        for k in (2,3,4):
            km=KMeans(n_clusters=k,n_init=20,random_state=42).fit(x)
            candidates.append((silhouette_score(x,km.labels_),k,km))
        sil,k,model=max(candidates,key=lambda x:x[0])
        alternate=KMeans(n_clusters=k,n_init=20,random_state=73).fit(x)
        diagnostics.append(dict(начало=start,состояний=k,силуэт=sil,
                                устойчивость_ARI=adjusted_rand_score(model.predict(y),alternate.predict(y)),
                                обучающих_дат=len(train),проверочных_дат=len(test)))
        state=test.copy()
        state['state']=model.predict(y)
        state['distance']=model.transform(y).min(axis=1)
        state['fold']=start
        outputs.append(state.reset_index())
    result=pd.concat(outputs,ignore_index=True)
    return result,pd.DataFrame(diagnostics)


def event_studies(panel):
    """Проверяем поведение события и сравнимых дат одного индекса."""
    rows=[]
    for sec,g in panel.groupby('SECID'):
        g=g.sort_values('TRADEDATE').reset_index(drop=True)
        last=-21
        for i in np.flatnonzero(g.squeeze_entry):
            if i-last<=20: continue
            last=i
            event=g.iloc[i]
            if pd.isna(event.future_var10) or event.v20<=0: continue
            pool=g.iloc[max(0,i-120):max(0,i-20)].copy()
            pool=pool[~pool['squeeze'].eq(True)].dropna(subset=['v20','rvi','future_var10','ret5'])
            if pool.empty or not np.isfinite(event.rvi) or not np.isfinite(event.ret5): continue
            distance=(np.log(pool.v20/event.v20).abs()+np.log(pool.rvi/event.rvi).abs()
                      +(pool.ret5-event.ret5).abs()/np.sqrt(event.v20*5))
            control=pool.loc[distance.idxmin()]
            rows.append(dict(sector=sec,date=event.TRADEDATE,control_date=control.TRADEDATE,
                             distance=distance.min(),effect=np.log(event.future_var10/event.v20)-
                             np.log(control.future_var10/control.v20),
                             event_log_v20=np.log(event.v20),control_log_v20=np.log(control.v20),
                             event_log_rvi=np.log(event.rvi),control_log_rvi=np.log(control.rvi),
                             event_ret5=event.ret5,control_ret5=control.ret5,
                             event_future=event.future_var10,control_future=control.future_var10))
    events=pd.DataFrame(rows)
    calendar=sorted(panel.TRADEDATE.unique())
    summary=[]
    for sec,g in events.groupby('sector'):
        summary.append(dict(sector=sec,**bootstrap(g.effect,g.date,calendar)))
    summary=pd.DataFrame(summary)
    if len(summary): summary['q_BH']=multipletests(summary.p,method='fdr_bh')[1]
    return events,summary


def intersector_tests(panel):
    """Вторичные проверки трёх лагов для каждого упорядоченного сочетания отраслей."""
    a=panel.pivot(index='TRADEDATE',columns='SECID',values='breakout_up')
    y=panel.pivot(index='TRADEDATE',columns='SECID',values='future_ret5')
    sq=panel.pivot(index='TRADEDATE',columns='SECID',values='squeeze')
    calendar=a.index
    rows=[]
    for source in SECTORS:
        for target in SECTORS:
            if source==target: continue
            for lag in (1,2,3):
                # Сравниваем сжатие цели при наличии/отсутствии недавнего сигнала источника.
                x=a[source].shift(lag)
                mask=sq[target].eq(True)&x.notna()&y[target].notna()
                pos=y.loc[mask & x.eq(1),target]
                neg=y.loc[mask & x.eq(0),target]
                if len(pos)<5 or len(neg)<5: continue
                daily=pd.DataFrame({'y':y.loc[mask,target], 'signal':x.loc[mask]})
                # Сохраняем обе группы и перекрёстную зависимость в одном временном блоке.
                data=np.column_stack([daily.y.where(daily.signal.eq(1),0).reindex(calendar,fill_value=0),
                                      daily.signal.eq(1).astype(int).reindex(calendar,fill_value=0),
                                      daily.y.where(daily.signal.eq(0),0).reindex(calendar,fill_value=0),
                                      daily.signal.eq(0).astype(int).reindex(calendar,fill_value=0)])
                rng=np.random.default_rng(42); n=len(calendar)
                idx=((rng.integers(n,size=(2000,(n+19)//20,1))+np.arange(20))%n).reshape(2000,-1)[:,:n]
                sums=data[idx].sum(axis=1)
                ok=(sums[:,1]>0)&(sums[:,3]>0)
                sims=sums[ok,0]/sums[ok,1]-sums[ok,2]/sums[ok,3]
                if len(sims)<500: continue
                effect=pos.mean()-neg.mean()
                lo,hi=np.quantile(sims,[.025,.975])
                p=(1+np.sum(abs(sims-effect)>=abs(effect)))/(1+len(sims))
                rows.append(dict(source=source,target=target,lag=lag,n_signal=len(pos),n_control=len(neg),
                                 effect=effect,low=lo,high=hi,p=p))
    result=pd.DataFrame(rows)
    if len(result): result['q_BH']=multipletests(result.p,method='fdr_bh')[1]
    return result


def robustness_and_false(panel):
    """Устойчивость после общего падения и возврат после ложного верхнего пробоя."""
    q=panel.pivot(index='TRADEDATE',columns='SECID',values='ret5')
    down=panel.pivot(index='TRADEDATE',columns='SECID',values='breakout_down')
    nxt=panel.pivot(index='TRADEDATE',columns='SECID',values='future_ret5')
    rows=[]
    above=panel.assign(above_sma=panel.CLOSE>panel.bb_mid).pivot(index='TRADEDATE',columns='SECID',values='above_sma')
    for sec in SECTORS:
        others=[x for x in SECTORS if x!=sec]
        for threshold,require_sma in [(3,False),(4,True)]:
            mask=down[others].sum(axis=1).ge(threshold)&down[sec].eq(0)
            if require_sma:
                mask=mask & above[sec]
            observed=nxt.loc[mask,sec]-nxt.loc[mask,others].mean(axis=1)
            rows.append(dict(sector=sec,events=observed.notna().sum(),
                             mean_relative=observed.mean(),
                             note=f'пробой вниз у не менее {threshold} других секторов; выше SMA20: {require_sma}'))
    false=panel[panel.end5.notna() & ~panel.ohlc_suspect & panel.bw_percentile.notna()].groupby('SECID').apply(
        lambda g:pd.Series({'ложный_верхний':int(g.false_up.sum()),
                            'возврат_к_средней_доля':g.loc[g.false_up,'reversion5'].mean(),
                            'контроль_без_пробоя':g.loc[~g.false_up & g.pct.gt(.8),'reversion5'].mean(),
                            'контроль_n':int((~g.false_up & g.pct.gt(.8)).sum()),
                            'ложный_с_тенью_и_оборотом':int(g.false_up_strong.sum()),
                            'возврат_после_строгого':g.loc[g.false_up_strong,'reversion5'].mean()}),include_groups=False).reset_index()
    return pd.DataFrame(rows),false


def fit_optuna(panel,n_trials=60):
    """Три временных квартала, одна оценка на дату и сектор, QLIKE."""
    usable=panel.dropna(subset=FEATURES+['end10','future_var10']).copy()
    usable['scale']=(usable.v5*.5+usable.v20*.5).clip(lower=1e-8)
    dev=FOLDS[:3]
    counts=[]
    def partitions(start,stop):
        tr=usable[usable.end10<pd.Timestamp(start)]
        val=usable[(usable.TRADEDATE>=pd.Timestamp(start))&(usable.end10<pd.Timestamp(stop))]
        assert tr.end10.max()<val.TRADEDATE.min() and val.end10.max()<pd.Timestamp(stop)
        return tr,val
    for start,stop in FOLDS:
        tr,val=partitions(start,stop)
        counts.append(dict(fold=start,train=len(tr),test=len(val),last_train=tr.end10.max(),first_test=val.TRADEDATE.min(),last_end=val.end10.max()))
    def objective(trial):
        params=dict(max_iter=trial.suggest_int('max_iter',100,700,step=50),
                    max_leaf_nodes=trial.suggest_int('max_leaf_nodes',5,31),
                    min_samples_leaf=trial.suggest_int('min_samples_leaf',20,120),
                    learning_rate=trial.suggest_float('learning_rate',.015,.15,log=True),
                    l2_regularization=trial.suggest_float('l2_regularization',.01,20,log=True),
                    loss='poisson',early_stopping=False,random_state=42)
        total=[]
        for start,stop in dev:
            train,val=partitions(start,stop)
            m=HistGradientBoostingRegressor(**params)
            m.fit(train[FEATURES],train.future_var10/train.scale)
            pred=np.maximum(m.predict(val[FEATURES])*val.scale,1e-10)
            total.append(loss(val.future_var10,pred).mean())
        return float(np.mean(total))
    study=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective,n_trials=n_trials,n_jobs=1,show_progress_bar=False)
    final_train,test=partitions(*FOLDS[-1])
    params=dict(study.best_params,loss='poisson',early_stopping=False,random_state=42)
    model=HistGradientBoostingRegressor(**params).fit(final_train[FEATURES],final_train.future_var10/final_train.scale)
    pred=np.maximum(model.predict(test[FEATURES])*test.scale,1e-10)
    linear=make_pipeline(StandardScaler(),GammaRegressor(alpha=.15,max_iter=500))
    linear.fit(np.log(final_train[['v1','v5','v20']].clip(lower=1e-9)),final_train.future_var10.clip(lower=1e-12)*10000)
    har=linear.predict(np.log(test[['v1','v5','v20']].clip(lower=1e-9)))/10000
    output=test[['SECID','TRADEDATE','end10','future_var10','v20']].copy()
    output['optuna']=pred
    output['har']=har
    # Абляция при одних и тех же параметрах: из группы исключаются
    # макроэкономика и совместное состояние, соответственно.
    macro=['market_ret','rvi','rate','cny','usdrub','rgbi','brent_rub','gold']
    for name,removed in [('без_макрофакторов',macro),('только_своя_отрасль',macro+STATE_COLS)]:
        cols=[col for col in FEATURES if col not in removed]
        reduced=HistGradientBoostingRegressor(**params)
        reduced.fit(final_train[cols],final_train.future_var10/final_train.scale)
        output[name]=np.maximum(reduced.predict(test[cols])*test.scale,1e-10)
    rows=[]
    for name in ['optuna','har','v20','без_макрофакторов','только_своя_отрасль']:
        rows.append(dict(модель=name,n=len(output),qlike=loss(output.future_var10,output[name]).mean(),
                         mae=(output.future_var10-output[name]).abs().mean()))
    dates=sorted(output.TRADEDATE.unique())
    comparisons=[]
    for ref in ['har','v20','без_макрофакторов','только_своя_отрасль']:
        diff=loss(output.future_var10,output.optuna)-loss(output.future_var10,output[ref])
        comparisons.append(dict(ориентир=ref,**bootstrap(diff,output.TRADEDATE,dates)))
    # Один и тот же рыночный день находится в одной части; датировка и порядок заданы явно.
    comparisons=pd.DataFrame(comparisons)
    comparisons['q_BH']=multipletests(comparisons.p,method='fdr_bh')[1]
    manifest=dict(seed=42,n_trials=n_trials,features=FEATURES,validation=FOLDS,
                  best=study.best_params,development_loss=study.best_value,
                  study='Optuna TPE, three time folds, QLIKE',
                  source_sha256=hashlib.sha256(Path('data/raw/sector_indices.parquet').read_bytes()).hexdigest())
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/'protocol.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    study.trials_dataframe().to_csv(DEST/'optuna_trials.csv',index=False)
    bundle={'model':model,'features':FEATURES,'scale':'0.5*v5 + 0.5*v20, минимум 1e-8',
            'decision':'после закрытия дня','horizon':'10 сессий','best_params':study.best_params}
    joblib.dump(bundle,DEST/'sector_volatility_model.joblib',compress=3)
    restored=joblib.load(DEST/'sector_volatility_model.joblib')
    np.testing.assert_allclose(restored['model'].predict(test[restored['features']])*test.scale,pred,rtol=1e-10)
    output.to_parquet(DEST/'predictions.parquet',index=False)
    return output,pd.DataFrame(rows),comparisons,pd.DataFrame(counts),study


def attribution(panel,stocks):
    """Сводка движения акций выборки, без утверждения о весах индекса."""
    events=panel[panel.squeeze_entry | panel.breakout_up.eq(1) | panel.breakout_down.eq(1)]
    stocks=stocks[['SECID','SECTOR_CODE','TRADEDATE','LOG_RETURN_1D','VALUE','SHORTNAME']].copy()
    stocks.TRADEDATE=pd.to_datetime(stocks.TRADEDATE)
    matched=events[['SECID','TRADEDATE','squeeze_entry','breakout_up','breakout_down']].merge(
        stocks,left_on=['SECID','TRADEDATE'],right_on=['SECTOR_CODE','TRADEDATE'],how='left',validate='1:m',suffixes=('_sector','_stock'))
    matched.to_parquet(DEST/'event_stocks.parquet',index=False)
    return matched
