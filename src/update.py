"""Инкрементальная загрузка всех источников с полным каузальным пересчётом.

Сеть обновляет дельту с перекрытием; признаки пересобираются по общей истории.
Это сознательно дешевле риска несогласованных rolling-признаков на 32 тыс. строк.
"""
from __future__ import annotations
from pathlib import Path
import json
import tempfile
import pandas as pd
from .config import DATE_FROM, DATE_TILL
from .extract import load_sources
from .oilprice import fetch_urals
from .pipeline import build_dataset, save_dataset, rfsd_context

FILES = {
    "df_moex_sec_raw": "moex_securities.parquet", "df_moex_daily_raw": "moex_daily_45_ext.parquet",
    "df_moex_hourly_raw": "moex_hourly_45_ext.parquet", "df_sector_idx_raw": "sector_indices.parquet",
    "df_imoex_raw": "imoex.parquet", "df_rvi_raw": "rvi.parquet", "df_cbr_fx_raw": "cbr_fx.parquet",
    "df_cbr_kr_raw": "cbr_keyrate.parquet", "df_cbr_met_raw": "cbr_metals.parquet",
    "df_moex_met_raw": "moex_metals.parquet", "df_rgbi_raw": "moex_rgbi.parquet",
    "df_rusfar_raw": "moex_rusfar.parquet", "df_rugold_raw": "moex_rugold.parquet",
    "df_forts_br_raw": "moex_forts_br.parquet", "df_forts_ng_raw": "moex_forts_ng.parquet",
    "df_fred_raw": "fred_commodities.parquet", "df_news_moex_raw": "news_moex.parquet",
    "df_urals_raw": "urals_oilprice.parquet"}


def date_column(df):
    return next((c for c in ["TRADEDATE", "begin", "published_at", "DATE", "DT", "Date"] if c in df), None)


def source_dates(df):
    col = date_column(df)
    if col is None:
        return None
    dates = pd.to_datetime(df[col], dayfirst=col == "Date", errors="raise")
    if dates.dt.tz is not None:
        dates = dates.dt.tz_convert("Europe/Moscow").dt.tz_localize(None)
    return dates


def truncate_sources(sources, end, start=None):
    result = {}
    for key, df in sources.items():
        if df is None:
            result[key] = None; continue
        dates = source_dates(df)
        if dates is None:
            result[key] = df.copy(); continue
        mask = dates.dt.normalize().le(pd.Timestamp(end))
        if start is not None:
            mask &= dates.dt.normalize().ge(pd.Timestamp(start))
        result[key] = df.loc[mask].copy()
    return result


def _keys(name, df):
    if name == "df_moex_sec_raw": return ["SECID"]
    if name == "df_moex_hourly_raw": return ["SECID", "begin"]
    if name == "df_news_moex_raw": return ["id"]
    if name == "df_cbr_fx_raw": return ["Id", "Date"]
    if name == "df_cbr_met_raw": return ["Code", "Date"]
    if name == "df_cbr_kr_raw": return ["DT"]
    if name == "df_fred_raw": return ["INDICATOR", "DATE"]
    if name == "df_urals_raw": return ["TRADEDATE"]
    return ["SECID", "TRADEDATE"]


def merge_snapshots(base, delta):
    result = {}
    for name in set(base) | set(delta):
        a, b = base.get(name), delta.get(name)
        if b is None or b.empty:
            result[name] = a.copy() if a is not None else None
        elif a is None or a.empty:
            result[name] = b.copy()
        else:
            result[name] = pd.concat([a, b], ignore_index=True).drop_duplicates(_keys(name, b), keep="last")
    return result


def watermarks(sources):
    rows = []
    for name, df in sources.items():
        if df is None: continue
        dates = source_dates(df)
        if dates is None: continue
        group = "SECID" if "SECID" in df else "Id" if "Id" in df else "INDICATOR" if "INDICATOR" in df else None
        if group:
            x = pd.DataFrame({"instrument": df[group], "date": dates}).groupby("instrument").date.max()
            rows.extend({"source": name, "instrument": str(k), "last_date": str(v)} for k, v in x.items())
        else:
            rows.append({"source": name, "instrument": "all", "last_date": str(dates.max())})
    return rows


def run_incremental_update(root, target_date=DATE_TILL, *, sources=None, fetch_delta=None, persist=True):
    root = Path(root)
    if pd.Timestamp(target_date) > pd.Timestamp(DATE_TILL):
        raise ValueError("Update exceeds the approved research window; update config explicitly")
    if sources is None:
        sources, _, _ = load_sources(root, include_oil=False)
    # Inspect all sources; never infer global freshness from MAX(stock date).
    last_stock = source_dates(sources["df_moex_daily_raw"]).max().normalize()
    overlap = max(pd.Timestamp(DATE_FROM), min(last_stock, pd.Timestamp(target_date)) - pd.Timedelta(days=40))
    start = overlap.strftime("%Y-%m-%d")
    if fetch_delta is None:
        with tempfile.TemporaryDirectory(prefix="moex_delta_") as td:
            delta, _, _ = load_sources(Path(td), refresh=True, start=start, end=target_date, include_oil=False)
        # Optional external context failure must not corrupt market features.
        oil, _ = fetch_urals(root, DATE_FROM, target_date)
        delta["df_urals_raw"] = oil
    else:
        delta = fetch_delta(start, target_date)
    merged = truncate_sources(merge_snapshots(sources, delta), target_date)
    prepared = build_dataset(merged, end=target_date)
    audit = {"target_date": target_date, "network_overlap_start": start,
             "before": watermarks(sources), "after": watermarks(merged),
             "recalculation": "full causal history; no reuse of stale factor tables"}
    if persist:
        for key, filename in FILES.items():
            df = merged.get(key)
            if df is not None:
                path = root / "data/raw" / filename
                tmp = path.with_suffix(".parquet.tmp"); df.to_parquet(tmp, index=False); tmp.replace(path)
        save_dataset(root, prepared, rfsd_context(root))
        from .audit import source_manifest
        status_path = root / "data/raw/urals_status.json"
        oil_status = json.loads(status_path.read_text()) if status_path.exists() else {}
        source_manifest(root, merged, {}, oil_status)
        (root / "data/quality/incremental_status.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    return prepared, audit
