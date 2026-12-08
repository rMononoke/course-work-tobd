"""Сопоставление объёмов нового и сохранённого снимка без замены исходников."""
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
from .config import SECTOR_TICKERS, SECTOR_NAMES

def compare_raw_snapshots(root):
    root=Path(root); original=root/'data/raw'; downloaded=root/'data/results_2_5/network_snapshot/data/raw'
    files=sorted({p.name for p in original.glob('*.parquet')} | {p.name for p in downloaded.glob('*.parquet')})
    rows=[]
    for name in files:
        a,b=original/name,downloaded/name
        old=pq.ParquetFile(a).metadata.num_rows if a.exists() else None
        new=pq.ParquetFile(b).metadata.num_rows if b.exists() else None
        rows.append({'файл':name,'роль':'источник текущего загрузчика' if b.exists() else 'дополнительный локальный файл; не загружается в 2.2',
                     'строк_исходный':old,'строк_новый':new,
                     'разница_строк':new-old if new is not None and old is not None else None,
                     'оба_файла_доступны':a.exists() and b.exists()})
    return pd.DataFrame(rows)

def api_equity_coverage(root):
    """Сверить 45 запланированных тикеров с реально полученными данными."""
    raw=Path(root)/'data/results_2_5/network_snapshot/data/raw'
    daily=pd.read_parquet(raw/'moex_daily_45_ext.parquet',columns=['CANONICAL_SECID','TRADEDATE'])
    hourly=pd.read_parquet(raw/'moex_hourly_45_ext.parquet',columns=['CANONICAL_SECID','begin'])
    daily['TRADEDATE']=pd.to_datetime(daily.TRADEDATE)
    hourly['begin']=pd.to_datetime(hourly['begin'])
    da=daily.groupby('CANONICAL_SECID').TRADEDATE.agg(дневных_строк='size',начало='min',конец='max')
    ho=hourly.groupby('CANONICAL_SECID')['begin'].agg(часовых_строк='size')
    rows=[]
    for sec,tickers in SECTOR_TICKERS.items():
        for ticker in tickers:
            a=da.loc[ticker] if ticker in da.index else None
            b=ho.loc[ticker] if ticker in ho.index else None
            rows.append({'отрасль':SECTOR_NAMES[sec],'тикер':ticker,
                         'дневных_строк':int(a['дневных_строк']) if a is not None else 0,
                         'часовых_строк':int(b['часовых_строк']) if b is not None else 0,
                         'начало_дневной_истории':a['начало'] if a is not None else None,
                         'конец_дневной_истории':a['конец'] if a is not None else None})
    return pd.DataFrame(rows)
