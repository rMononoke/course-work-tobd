"""Профилирование исходных снимков и воспроизводимый аудит данных."""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import duckdb
import pandas as pd
import requests


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_rfsd(root, revision="main"):
    """Не подменять отсутствие RFSD: скачать реальный Parquet при необходимости."""
    for year in (2023, 2024, 2025):
        p = root / f"RFSD/year={year}/part-0.parquet"
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/irlspbru/RFSD/resolve/{revision}/RFSD/year={year}/part-0.parquet"
            with requests.get(url, stream=True, timeout=120) as response:
                response.raise_for_status()
                tmp = p.with_suffix(".download")
                with tmp.open("wb") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
                tmp.replace(p)


def source_manifest(root, raw, timings, oil_status):
    root = Path(root)
    records = []
    for path in sorted(list((root / "data/raw").glob("*.parquet")) + list((root / "RFSD").glob("year=*/part-0.parquet"))):
        records.append({"path": str(path.relative_to(root)), "bytes": path.stat().st_size,
                        "sha256": sha256(path), "observed_at_utc": datetime.now(timezone.utc).isoformat(),
                        "downloaded_at_utc": None,
                        "provenance": "local_snapshot; original download time unavailable"})
    report = {"files": records, "oilprice": oil_status,
              "timings_this_run_seconds": timings,
              "mode": "cached snapshots unless explicitly refreshed",
              "source_urls": {"moex": "https://iss.moex.com/iss/", "cbr": "https://www.cbr.ru/",
                              "fred": "https://fred.stlouisfed.org/graph/fredgraph.csv",
                              "rfsd": "https://huggingface.co/datasets/irlspbru/RFSD"}}
    if oil_status.get("checked_at_utc"):
        for record in records:
            if record["path"].endswith("urals_oilprice.parquet"):
                record.update(downloaded_at_utc=oil_status["checked_at_utc"], provenance="OilPriceAPI authenticated history")
    p = root / "data/quality/source_manifest.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def profile_sources(raw):
    rows = []
    for name, df in raw.items():
        if df is None:
            continue
        date_col = next((c for c in ["TRADEDATE", "begin", "published_at", "DATE", "DT", "Date"] if c in df), None)
        dates = pd.to_datetime(df[date_col], dayfirst=date_col == "Date", errors="coerce") if date_col else None
        rows.append({"source": name, "rows": len(df), "columns": len(df.columns),
                     "missing_cells": int(df.isna().sum().sum()),
                     "first_date": str(dates.min()) if dates is not None else None,
                     "last_date": str(dates.max()) if dates is not None else None})
    return pd.DataFrame(rows)


def rfsd_profile(root):
    con = duckdb.connect()
    glob = str(root / "RFSD/year=*/part-0.parquet")
    result = con.execute("""SELECT year, count(*) rows_count,
        sum(CASE WHEN filed=1 THEN 1 ELSE 0 END) filed,
        sum(CASE WHEN outlier=1 THEN 1 ELSE 0 END) outlier,
        sum(CASE WHEN imputed=1 THEN 1 ELSE 0 END) imputed
        FROM read_parquet(?, hive_partitioning=true) GROUP BY year ORDER BY year""", [glob]).df()
    con.close()
    return result
