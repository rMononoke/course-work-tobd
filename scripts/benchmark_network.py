"""Полная реальная выгрузка 2.2 в изолированное хранилище с журналом времени."""
from pathlib import Path
import sys, json, time, collections
from datetime import datetime, timezone
import requests
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.extract import load_sources
from src.oilprice import load_project_env
OUT=ROOT/'data/results_2_5'
SNAP=OUT/'network_snapshot'
LOG=OUT/'network_requests.jsonl'
STATUS=OUT/'network_status.json'
load_project_env(ROOT)
SNAP.mkdir(parents=True,exist_ok=True)
LOG.write_text('')
original=requests.Session.request
counts=collections.Counter()
def classify(url):
    if 'oilpriceapi.com' in url:return 'OilPriceAPI — Urals'
    if 'fred.stlouisfed.org' in url:return 'FRED — сырьевые ряды'
    if 'cbr.ru' in url:return 'ЦБ РФ — курсы, ставка и металлы'
    if '/sitenews' in url:return 'MOEX — биржевые новости'
    if '/markets/shares/' in url and '/candles' in url:return 'MOEX — часовые свечи акций'
    if '/history/engines/stock/markets/shares/' in url:return 'MOEX — дневные данные акций'
    if '/markets/shares/' in url:return 'MOEX — справочник акций'
    if '/history/engines/futures/' in url:return 'MOEX — фьючерсы BR и NG'
    if '/markets/index/' in url:return 'MOEX — индексы'
    if '/engines/currency/' in url:return 'MOEX — валютные металлы'
    return 'Прочие запросы'
def measured(self,method,url,*args,**kwargs):
    group=classify(url); start=time.perf_counter(); code=None; nbytes=0; exc=None
    try:
        response=original(self,method,url,*args,**kwargs); code=response.status_code; nbytes=len(response.content)
        return response
    except requests.RequestException as e:
        exc=type(e).__name__
        raise
    finally:
        row={'group':group,'method':method,'seconds':time.perf_counter()-start,'http_status':code,'bytes':nbytes,'exception':exc}
        with LOG.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        counts[group]+=1
        if sum(counts.values())%50==0:print('Выполнено запросов:',sum(counts.values()),'| текущий источник:',group,flush=True)
requests.Session.request=measured
started=time.perf_counter(); record={'status':'running','started_utc':datetime.now(timezone.utc).isoformat(),'snapshot_dir':str(SNAP.relative_to(ROOT))}
STATUS.write_text(json.dumps(record,ensure_ascii=False,indent=2))
try:
    raw,internal,oil=load_sources(SNAP,refresh=True)
    record.update(status='complete',total_seconds=time.perf_counter()-started,request_count=sum(counts.values()),
                  rows={name:len(df) if df is not None else None for name,df in raw.items()},oil_status=oil,
                  files=[str(x.relative_to(SNAP)) for x in sorted((SNAP/'data/raw').glob('*.parquet'))])
    print('СЕТЕВАЯ ВЫГРУЗКА ЗАВЕРШЕНА:',round(record['total_seconds'],2),'с; запросов:',record['request_count'],flush=True)
except Exception as e:
    record.update(status='failed',total_seconds=time.perf_counter()-started,request_count=sum(counts.values()),
                  error_type=type(e).__name__,error_message=str(e)[:500])
    print('СЕТЕВАЯ ВЫГРУЗКА ПРЕРВАНА:',type(e).__name__,str(e)[:250],flush=True)
    raise
finally:
    requests.Session.request=original
    record['finished_utc']=datetime.now(timezone.utc).isoformat()
    STATUS.write_text(json.dumps(record,ensure_ascii=False,indent=2))
