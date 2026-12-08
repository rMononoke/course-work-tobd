"""Дневные сигналы после закрытия и проверка на следующих торговых сессиях."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from threadpoolctl import threadpool_limits

OUT = Path("data/results_2_4")
BASE = ["v1", "v5", "v20"]
BB = ["bw", "pct", "bw_change", "width_atr", "rsi", "walk", "w", "m"]
CONTEXT = ["INTRADAY_RET_STD", "EVENING_VOL_SHARE", "RVI_CLOSE", "IMOEX_RET_1D",
           "RGBI_CLOSE_LAG1D", "USD_RUB_LAG1D", "KEY_RATE_PCT_LAG1D"]


def segment(g):
    g = g.copy()
    c = g.CLOSE
    avg = c.rolling(20).mean()
    width = 4*c.rolling(20).std(ddof=0)
    upper, lower = avg+width/2, avg-width/2
    g["bw"] = width/avg
    g["pct"] = (c-lower)/width.replace(0,np.nan)
    g["bw_change"] = g.bw.diff(5)
    atr = pd.concat([g.HIGH-g.LOW,(g.HIGH-c.shift()).abs(),(g.LOW-c.shift()).abs()],axis=1).max(axis=1).rolling(14).mean()
    g["width_atr"] = width/atr
    gain = c.diff().clip(lower=0).rolling(14).sum()
    loss = -c.diff().clip(upper=0).rolling(14).sum()
    g["rsi"] = 100*gain/(gain+loss)
    threshold = g.bw.shift().rolling(120).quantile(.1)
    g["ready"] = threshold.notna()
    g["squeeze"] = g.bw.le(threshold)
    g["entry"] = g["squeeze"] & ~g["squeeze"].shift(fill_value=False)
    g["breakout"] = ((g.pct.gt(1)&g.pct.shift().le(1)).astype(int)
                     -(g.pct.lt(0)&g.pct.shift().ge(0)).astype(int))
    g["walk"] = ((g.pct.rolling(3).min()>.8).astype(int)-(g.pct.rolling(3).max()<.2).astype(int))*(g.VOLUME>g.VOLUME.shift().rolling(20).mean())
    for name,sign in [("w",1),("m",-1)]:
        prices = sign*c.to_numpy()
        band = g.pct.to_numpy() if sign==1 else 1-g.pct.to_numpy()
        strength = sign*g.rsi.to_numpy()
        flags = np.zeros(len(c),int)
        first_date = np.full(len(c), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        second_date = np.full(len(c), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        neck_date = np.full(len(c), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        neck_value = np.full(len(c), np.nan)
        last = pending = None
        for t in range(4,len(c)):
            i=t-2
            if prices[i] < min(prices[i-2:i]) and prices[i] < min(prices[i+1:t+1]):
                if last is not None and 5<=i-last<=40 and band[last]<0 and 0<band[i]<1 and strength[i]>strength[last] and abs(prices[i]-prices[last])<=atr.iloc[i]:
                    neck = last + np.argmax(prices[last:i+1])
                    pending=(i,prices[neck],last,neck)
                last=i
            if pending and t-pending[0]<=20 and prices[t]>pending[1]:
                flags[t]=1
                first_date[t]=g.TRADEDATE.iloc[pending[2]]
                second_date[t]=g.TRADEDATE.iloc[pending[0]]
                neck_date[t]=g.TRADEDATE.iloc[pending[3]]
                neck_value[t]=c.iloc[pending[3]]
                pending=None
        g[name]=flags
        g[name+"_first_date"]=first_date
        g[name+"_second_date"]=second_date
        g[name+"_neck_date"]=neck_date
        g[name+"_neck_value"]=neck_value
    r2=np.log(c).diff()**2
    for n in (1,5,20):
        g[f"v{n}"]=r2.rolling(n).mean()
    for n in (5,10,20):
        g[f"future{n}"]=r2.rolling(n).mean().shift(-n)
        good=g.IS_HOURLY_COMPLETE.astype(float).rolling(n).min().shift(-n).eq(1)
        g.loc[~good,f"future{n}"]=np.nan
    g["end"]=g.TRADEDATE.shift(-10)
    move=(c.shift(-10)-g.OPEN.shift(-1))/atr
    g["direction"]=np.sign(move).where(move.abs()>1,0).where(move.notna())
    # Первый достигнутый барьер; порядок касаний внутри одной свечи неизвестен.
    outcome=np.full(len(g),np.nan)
    for t in np.flatnonzero(g.breakout):
        if t+10>=len(g) or pd.isna(g.future10.iloc[t]): continue
        price=g.OPEN.iloc[t+1]
        up,down=price+atr.iloc[t],price-atr.iloc[t]
        outcome[t]=0
        for j in range(t+1,t+11):
            op,hi,lo=g.OPEN.iloc[j],g.HIGH.iloc[j],g.LOW.iloc[j]
            if op>=up or op<=down:
                outcome[t]=1 if op>=up else -1
                break
            if hi>=up or lo<=down:
                outcome[t]=np.nan if hi>=up and lo<=down else (1 if hi>=up else -1)
                break
    g["barrier_side"]=outcome
    return g


def prepare():
    d=pd.read_parquet("data/processed/unified_daily.parquet")
    d.TRADEDATE=pd.to_datetime(d.TRADEDATE)
    return pd.concat([segment(g.sort_values("TRADEDATE")) for _,g in d.groupby(["SECID","SEGMENT_ID"])]).reset_index(drop=True)


def garch(train, test):
    # Gaussian QMLE при нулевом среднем. Дисперсии в единицах процентной доходности.
    forecasts=pd.Series(index=test.index,dtype=float)
    for key,te in test.groupby("SECID"):
        hist=te.attrs["history"]
        available=hist[(hist.SECID==key)&(hist.TRADEDATE<test.TRADEDATE.min())].sort_values("TRADEDATE")
        parts=[v.v1.dropna().to_numpy()*10000 for _,v in available.groupby("SEGMENT_ID") if v.v1.notna().any()]
        x=np.concatenate(parts) if parts else np.array([])
        if len(x)<60: continue
        def objective(p):
            level,a,b=p
            v=np.concatenate([lfilter([1],[1,-b],level*(1-a-b)+a*np.r_[level,z[:-1]],zi=[b*level])[0] for z in parts])
            return np.mean(np.log(v)+x/v) if np.all(v>0) and a+b<1 else 1e6
        res=minimize(objective,[x.mean(),.08,.87],bounds=[(.0001,500),(.001,.6),(.01,.995)],constraints=[dict(type="ineq",fun=lambda p:.999-p[1]-p[2])],method="SLSQP")
        if not res.success: continue
        level,a,b=res.x
        # Использовать полную историю доходностей текущего сегмента до даты прогноза.
        for _,rows in te.groupby("SEGMENT_ID"):
            hist=te.attrs.get("history")
            s=hist[(hist.SECID==key)&(hist.SEGMENT_ID==rows.SEGMENT_ID.iloc[0])].sort_values("TRADEDATE")
            v=level
            for idx,val in s.v1.items():
                v=level if pd.isna(val) else level*(1-a-b)+a*val*10000+b*v
                if idx in rows.index:
                    forecasts[idx]=(level+(v-level)*np.mean((a+b)**np.arange(10)))/10000
    return forecasts


def evaluate(d):
    from time import perf_counter
    out=[]
    valid=d[d.ML_ELIGIBLE & d.ready].dropna(subset=BASE+BB+CONTEXT+["future10","direction","NEWS_COUNT_DAILY_LAG1"])
    for start,stop in [("2025-04","2025-07"),("2025-07","2025-10"),("2025-10","2026-01"),("2026-01","2026-11-27")]:
        tr=valid[valid.end<pd.Timestamp(start)]
        te=valid[(valid.TRADEDATE>=pd.Timestamp(start))&(valid.end<pd.Timestamp(stop))].copy()
        def record(name,task,p,sec):
            tab=te[["SECID","TRADEDATE","SECTOR_CODE","end","future10","direction","regime","shape","breakout","barrier_side"]].copy()
            tab=tab.assign(fold=start,model=name,task=task,prediction=np.asarray(p),seconds=sec)
            out.append(tab)
        for label,cols in [("regime",["IMOEX_RET_1D","RVI_CLOSE"]),("shape",["bw","bw_change","pct","width_atr"])]:
            fit=tr.drop_duplicates("TRADEDATE") if label=="regime" else tr
            km=make_pipeline(StandardScaler(),KMeans(3,n_init=10,random_state=42)).fit(fit[cols])
            te[label]=km.predict(te[cols])
        record("Persistence","variance",te.v20,0)
        t=perf_counter()
        te.attrs["history"]=d[["SECID","SEGMENT_ID","TRADEDATE","v1"]]
        pred=garch(tr,te)
        te.attrs.clear()
        record("GARCH","variance",pred,perf_counter()-t)
        record("Majority","direction",np.full(len(te),tr.direction.mode()[0]),0)
        for name,cols in [("Linear",BASE),("Boost-base",BASE),("Boost-BB",BASE+BB),("Boost-context",BASE+BB+CONTEXT),("Boost-news",BASE+BB+CONTEXT+["NEWS_COUNT_DAILY_LAG1"])]:
            for task in ["variance","direction"]:
                t=perf_counter()
                if task=="variance":
                    model=make_pipeline(StandardScaler(),Ridge()) if name=="Linear" else HistGradientBoostingRegressor(loss="poisson",max_iter=120,max_leaf_nodes=15,min_samples_leaf=45,early_stopping=False,random_state=42)
                    model.fit(tr[cols],tr.future10*10000)
                    p=np.maximum(model.predict(te[cols])/10000,1e-10)
                else:
                    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=300)) if name=="Linear" else HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,min_samples_leaf=45,early_stopping=False,random_state=42)
                    model.fit(tr[cols],tr.direction)
                    p=model.predict(te[cols])
                record(name,task,p,perf_counter()-t)
    return pd.concat(out,ignore_index=True)


def metrics(g):
    # Одинаковые даты и эмитенты для сравнения всех вариантов модели.
    g=g.dropna(subset=["prediction"])
    if g.task.iloc[0]=="direction":
        return pd.Series(dict(n=len(g),balanced_accuracy=balanced_accuracy_score(g.direction,g.prediction),macro_f1=f1_score(g.direction,g.prediction,average="macro")))
    ratio=g.future10.clip(lower=1e-14)/g.prediction.clip(lower=1e-14)
    return pd.Series(dict(n=len(g),qlike=(ratio-np.log(ratio)-1).mean(),mae=(g.future10-g.prediction).abs().mean()))


def events(d):
    rows=[]
    for _,g in d.groupby(["SECID","SEGMENT_ID"]):
        g=g.sort_values("TRADEDATE").reset_index(drop=True)
        last=-21
        for i in np.flatnonzero(g.entry & g.ready & g.ML_ELIGIBLE):
            if i-last<=20: continue
            last=i
            s=g.iloc[i]
            controls=g.iloc[max(0,i-120):max(0,i-20)]
            controls=controls[controls.ready & controls.ML_ELIGIBLE & ~controls["squeeze"]].dropna(subset=["v20","RVI_CLOSE","future20"])
            if controls.empty or pd.isna(s.future20): continue
            distance=np.abs(np.log(controls.v20/s.v20))+np.abs(np.log(controls.RVI_CLOSE/s.RVI_CLOSE))
            if distance.dropna().empty: continue
            c=controls.loc[distance.idxmin()]
            for h in (5,10,20):
                rows.append(dict(SECID=s.SECID,date=s.TRADEDATE,sector=s.SECTOR_CODE,h=h,control=c.TRADEDATE,distance=distance.min(),effect=np.log(s[f"future{h}"]/s.v20)-np.log(c[f"future{h}"]/c.v20)))
    return pd.DataFrame(rows)


def interval(e, dates):
    daily=e.groupby("date").effect.agg(["sum","count"]).reindex(dates,fill_value=0).to_numpy()
    rng=np.random.default_rng(42)
    idx=(rng.integers(len(daily),size=(2000,int(np.ceil(len(daily)/20)),1))+np.arange(20))%len(daily)
    sums=daily[idx.reshape(2000,-1)[:,:len(daily)]].sum(axis=1)
    lo,hi=np.nanquantile(np.divide(sums[:,0],sums[:,1],out=np.full(2000,np.nan),where=sums[:,1]>0),[.025,.975])
    return pd.Series(dict(events=len(e),effect=e.effect.mean(),low=lo,high=hi))
