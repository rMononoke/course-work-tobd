"""Сборка мастер-витрины, проверки допуска к ML и атомарное хранение."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from datetime import datetime, timezone
import json
import os
import sqlite3
import time
import duckdb
import numpy as np
import pandas as pd

from .config import DATE_FROM, DATE_TILL, SECTOR_NAMES
from .prepare import KEY, prepare_quotes, merge_daily, factor_correlations
from .macro import prepare_macro
from .news import annotate_news, aggregate_news

# Explicit allowlist. Dictionary annotations and revised descriptive data are excluded.
BASE_FEATURES = ["LOG_RETURN_1D", "EXCESS_RET_VS_SECTOR", "LOG_CLOSE_FFD", "LOG_VALUE",
                 "OPEN_GAP_PCT", "INTRADAY_RANGE_1D", "PARKINSON_VOL_1D", "GARMAN_KLASS_VOL_1D",
                 "HOURS_COUNT", "INTRADAY_RET_STD", "INTRADAY_HOURLY_HL_MEAN",
                 "FIRST_TRADED_HOUR_VALUE_SHARE", "EVENING_VOL_SHARE", "IMOEX_RET_1D", "RVI_CLOSE",
                 "KEY_RATE_PCT_LAG1D", "USD_RUB_LAG1D", "CNY_RUB_LAG1D",
                 "RGBI_CLOSE_LAG1D", "RUSFAR_PCT_LAG1D", "CBR_GOLD_RUB_LAG1D",
                 "BR_FUT_SETTLE_LAG1D", "NG_FUT_SETTLE_LAG1D", "NEWS_COUNT_DAILY_LAG1"]


@dataclass
class Prepared:
    daily: pd.DataFrame
    hourly: pd.DataFrame
    ml: pd.DataFrame
    quotes: dict
    macro_context: pd.DataFrame
    news: pd.DataFrame
    news_aggregates: dict
    correlations: pd.DataFrame
    correlation_counts: pd.DataFrame
    timings: dict
    quality: dict


def build_dataset(raw, *, start=DATE_FROM, end=DATE_TILL):
    timings = {}
    t = time.perf_counter(); quotes = prepare_quotes(raw)
    timings["Котировки, сплиты, FFD и сверка 1D/60m"] = time.perf_counter() - t
    t = time.perf_counter(); macro, context = prepare_macro(raw, start, end)
    corr, counts = factor_correlations(quotes["sector_indices"], context)
    timings["Макро и корреляции"] = time.perf_counter() - t
    t = time.perf_counter(); news = annotate_news(raw["df_news_moex_raw"], quotes["calendar"])
    aggregates = aggregate_news(news, quotes["calendar"], quotes["daily"].SECID.unique())
    timings["NLP, лемматизация и календарь"] = time.perf_counter() - t
    t = time.perf_counter(); daily = merge_daily(quotes, macro, aggregates)
    complete = daily[BASE_FEATURES].notna().all(axis=1)
    daily["ML_ELIGIBLE"] = (daily.ML_ELIGIBLE.eq(1) & complete).astype(int)
    # Keep prices as target-construction context, not as implicit input features.
    ids = KEY + ["SECTOR_CODE", "DECISION_AT", "SEGMENT_ID", "CONTIGUOUS_BARS",
                 "OPEN", "HIGH", "LOW", "CLOSE", "IS_GAP_DOWN_SHOCK", "DIVIDEND_STATUS"]
    ml = daily.loc[daily.ML_ELIGIBLE.eq(1), ids + BASE_FEATURES].reset_index(drop=True)
    quality = validate_dataset(daily, ml, quotes, news, aggregates)
    timings["Слияние и контроль"] = time.perf_counter() - t
    return Prepared(daily, quotes["hourly"], ml, quotes, context, news, aggregates,
                    corr, counts, timings, quality)


def validate_dataset(daily, ml, quotes, news, aggregates):
    if daily.duplicated(KEY).any() or quotes["hourly"].duplicated(["SECID", "begin"]).any():
        raise ValueError("Duplicate final keys")
    if len(daily) != len(quotes["daily"]):
        raise ValueError("Join changed stock row count")
    if len(ml) == 0 or ml[BASE_FEATURES].isna().any().any():
        raise ValueError("Empty/incomplete ML baseline")
    if not np.isfinite(ml[BASE_FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Infinite ML values")
    dated = daily.MACRO_SOURCE_DATE.notna()
    if not (daily.loc[dated, "MACRO_SOURCE_DATE"] < daily.loc[dated, "TRADEDATE"]).all():
        raise ValueError("Macro availability is not strictly lagged")
    if (news.PUBLISHED_AT_MSK > news.TRADEDATE.dt.tz_localize("Europe/Moscow") + pd.Timedelta(days=1)).fillna(False).any():
        raise ValueError("Future news assigned to past trading day")
    if int(aggregates["market"].NEWS_COUNT_DAILY.sum()) + news.TRADEDATE.isna().sum() != len(news):
        raise ValueError("News conservation failed")
    if ml.CONTIGUOUS_BARS.lt(60).any():
        raise ValueError("FFD window crosses trading halt")
    report = {"daily_rows": len(daily), "hourly_rows": len(quotes["hourly"]), "ml_rows": len(ml),
              "daily_columns": len(daily.columns), "ml_columns": len(ml.columns),
              "daily_duplicates": int(daily.duplicated(KEY).sum()),
              "hourly_duplicates": int(quotes["hourly"].duplicated(["SECID", "begin"]).sum()),
              "close_reconciliation_failures": int(quotes["reconciliation"].CLOSE_REL_ERROR.gt(1e-6).sum()),
              "hourly_incomplete_days": int(quotes["reconciliation"].IS_HOURLY_COMPLETE.eq(0).sum()),
              "daily_empty_rows_removed": len(quotes["removed_daily"]),
              "news_rows": len(news), "news_assigned": int(aggregates["market"].NEWS_COUNT_DAILY.sum()),
              "news_after_window": int(news.TRADEDATE.isna().sum()),
              "post_halt_bars": int(daily.IS_POST_HALT_BAR.sum()),
              "gap_down_candidates": int(daily.IS_GAP_DOWN_SHOCK.sum()),
              "feature_missing_cells": int(ml[BASE_FEATURES].isna().sum().sum()),
              "checks_passed": True,
              "limitations": ["Dividends are unverified; gap flags are not dividend labels",
                              "Dictionary sentiment and NER require human validation and are excluded from baseline",
                              "RFSD, FRED and Urals have no verified historical vintages; EDA only",
                              "Current issuer sample; historical index membership is not reconstructed",
                              "Pattern features, horizon labels and purged date folds belong to stage 2.4"]}
    return report


def rfsd_context(root):
    con = duckdb.connect()
    data = con.execute("""
    WITH mapped AS (
      SELECT year, CASE
        WHEN split_part(okved,'.',1) IN ('06','19') THEN 'MOEXOG'
        WHEN okved_section='K' THEN 'MOEXFN'
        WHEN split_part(okved,'.',1) IN ('61','62','63') THEN 'MOEXIT'
        WHEN split_part(okved,'.',1) IN ('10','11','21','47','86') THEN 'MOEXCN'
        WHEN split_part(okved,'.',1) IN ('07','24') THEN 'MOEXMM' END AS SECTOR_CODE,
        line_1600,line_1300,line_2110,line_2400,age
      FROM read_parquet(?, hive_partitioning=true)
      WHERE filed=1 AND imputed=0 AND outlier=0 AND line_1600>0 AND line_2110>0)
    SELECT year AS RFSD_YEAR, SECTOR_CODE, count(*) AS RFSD_ACTIVE_FIRMS,
      median(line_2110) AS RFSD_MED_REVENUE_K, median(line_1600) AS RFSD_MED_ASSETS_K,
      median(line_2400/line_2110) AS RFSD_MED_NET_MARGIN,
      median(line_1300/line_1600) AS RFSD_MED_EQUITY_RATIO, median(age) AS RFSD_MED_AGE
    FROM mapped WHERE SECTOR_CODE IS NOT NULL GROUP BY year, SECTOR_CODE
    ORDER BY SECTOR_CODE,year""", [str(root / "RFSD/year=*/part-0.parquet")]).df()
    con.close()
    data["USE_ROLE"] = "EDA_ONLY_NO_PUBLICATION_VINTAGE"
    return data


def coverage_table(daily):
    return daily.groupby(["SECTOR_CODE", "SECID"], as_index=False).agg(
        first_date=("TRADEDATE", "min"), last_date=("TRADEDATE", "max"), observations=("CLOSE", "size"),
        eligible_rows=("ML_ELIGIBLE", "sum"), halted_bars=("IS_POST_HALT_BAR", "sum"))


def _sqlite_frame(df):
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col].dtype):
            out[col] = out[col].map(lambda v: v.isoformat() if pd.notna(v) else None)
        elif col in ["TICKERS_LIST", "SECTORS_LIST"]:
            out[col] = out[col].map(lambda v: ",".join(v))
    return out


def _sql_table(conn, name, df, pk=(), fk=()):
    df = _sqlite_frame(df)
    columns = []
    for col in df:
        dtype = "INTEGER" if pd.api.types.is_integer_dtype(df[col]) else "REAL" if pd.api.types.is_numeric_dtype(df[col]) else "TEXT"
        columns.append(f'"{col}" {dtype}')
    if pk:
        columns.append("PRIMARY KEY (" + ",".join('"'+c+'"' for c in pk) + ")")
    columns.extend(f'FOREIGN KEY ("{column}") REFERENCES "{table}" ("{target}")' for column, table, target in fk)
    conn.execute(f'CREATE TABLE "{name}" (' + ",".join(columns) + ")")
    df.to_sql(name, conn, if_exists="append", index=False, chunksize=5000)


def save_dataset(root: Path, prepared: Prepared, rfsd: pd.DataFrame):
    root = Path(root); output = root / "data/processed"; output.mkdir(parents=True, exist_ok=True)
    quality_dir = root / "data/quality"; quality_dir.mkdir(parents=True, exist_ok=True)
    p = prepared
    tables = {"unified_daily": p.daily, "ml_daily": p.ml, "moex_hourly": p.hourly,
              "macro_context_eda": p.macro_context, "rfsd_sector_annual": rfsd}
    # Context and quality artifacts are intentionally separate from prediction inputs.
    for name, df in tables.items():
        tmp = output / (name + ".parquet.tmp"); df.to_parquet(tmp, index=False)
        tmp.replace(output / (name + ".parquet"))
    q = p.quotes
    q["reconciliation"].to_parquet(quality_dir / "daily_hourly_reconciliation.parquet", index=False)
    q["removed_daily"].to_parquet(quality_dir / "excluded_empty_daily.parquet", index=False)
    q["hourly_duplicates"].to_parquet(quality_dir / "hourly_alias_duplicates.parquet", index=False)
    coverage_table(p.daily).to_csv(quality_dir / "coverage_by_issuer.csv", index=False)
    p.correlations.to_csv(quality_dir / "factor_correlations.csv")
    p.correlation_counts.to_csv(quality_dir / "factor_correlation_counts.csv")
    p.news.drop(columns=["TICKERS_LIST", "SECTORS_LIST"]).to_parquet(output / "news_annotated.parquet", index=False)
    # Deterministic stratified sample for a real human audit; never invent gold labels.
    sample = p.news.groupby("EVENT_TYPE", group_keys=False).sample(n=10, random_state=42)
    sample = sample[["id", "raw_text", "EVENT_TYPE", "MENTIONED_TICKERS", "SENTIMENT_LABEL"]].copy()
    for col in ["GOLD_EVENT_TYPE", "GOLD_TICKERS", "GOLD_SENTIMENT"]:
        sample[col] = ""
    review = quality_dir / "news_manual_review.csv"
    if not review.exists():
        sample.to_csv(review, index=False)
    gap = p.daily[p.daily.IS_GAP_DOWN_SHOCK.eq(1)][KEY + ["OPEN_GAP_PCT", "LOG_RETURN_1D", "DIVIDEND_STATUS"]]
    gap.to_csv(quality_dir / "gap_candidates.csv", index=False)
    tmpdb = output / "market_research.db.tmp"
    if tmpdb.exists():
        tmpdb.unlink()
    with sqlite3.connect(tmpdb) as conn:
        conn.execute("PRAGMA foreign_keys=ON")
        _sql_table(conn, "sectors", pd.DataFrame({"SECTOR_CODE": list(SECTOR_NAMES), "SECTOR_NAME": list(SECTOR_NAMES.values())}), ("SECTOR_CODE",))
        issuers = p.daily[["SECID", "SECTOR_CODE"]].drop_duplicates()
        _sql_table(conn, "securities", issuers, ("SECID",), (("SECTOR_CODE", "sectors", "SECTOR_CODE"),))
        _sql_table(conn, "unified_daily", p.daily, KEY, (("SECID", "securities", "SECID"), ("SECTOR_CODE", "sectors", "SECTOR_CODE")))
        _sql_table(conn, "ml_daily", p.ml, KEY, (("SECID", "securities", "SECID"),))
        _sql_table(conn, "moex_hourly", p.hourly, ("SECID", "begin"), (("SECID", "securities", "SECID"),))
        _sql_table(conn, "rfsd_sector_annual", rfsd, ("SECTOR_CODE", "RFSD_YEAR"), (("SECTOR_CODE", "sectors", "SECTOR_CODE"),))
        _sql_table(conn, "macro_context_eda", p.macro_context, ("TRADEDATE",))
        _sql_table(conn, "news_annotated", p.news, ("id",))
        for name, table in p.news_aggregates.items():
            keys = ["SECID", "TRADEDATE"] if name == "ticker" else ["SECTOR_CODE", "TRADEDATE"] if name == "sector" else ["TRADEDATE"]
            _sql_table(conn, "news_"+name+"_daily", table, keys)
        # Empty evidence table accurately records that no dividend calendar is verified.
        conn.execute("CREATE TABLE dividends (SECID TEXT NOT NULL REFERENCES securities(SECID), ex_date TEXT NOT NULL, amount REAL, source_url TEXT NOT NULL, verified INTEGER NOT NULL CHECK(verified IN (0,1)), PRIMARY KEY(SECID,ex_date))")
        if conn.execute("PRAGMA foreign_key_check").fetchall():
            raise ValueError("SQLite FK violations")
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("SQLite integrity check failed")
    os.replace(tmpdb, output / "market_research.db")
    contract = {"schema_version": 2, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "master": "data/processed/unified_daily.parquet", "ml_input": "data/processed/ml_daily.parquet",
                "key": KEY, "decision": "23:59:59 Europe/Moscow, after full trading day t",
                "execution": "next exchange session opening; never same-day close",
                "baseline_feature_columns": BASE_FEATURES, "categorical_features": ["SECTOR_CODE"],
                "context_columns_not_features": [c for c in p.ml if c not in BASE_FEATURES + ["SECTOR_CODE"]],
                "rolling_group": ["SECID", "SEGMENT_ID"],
                "validation": "split unique market dates; purge overlapping target intervals; fit transforms on train only",
                "target": "not created; stage 2.4", "limitations": p.quality["limitations"]}
    (output / "feature_contract.json").write_text(json.dumps(contract, ensure_ascii=False, indent=2))
    (quality_dir / "quality_report.json").write_text(json.dumps(p.quality, ensure_ascii=False, indent=2))
    (quality_dir / "pipeline_timings.json").write_text(json.dumps(p.timings, ensure_ascii=False, indent=2))
    # Seal the completed artifact set only after every write and DB check succeeds.
    from .audit import sha256
    sealed = {"schema_version": 2, "created_at_utc": contract["created_at_utc"],
              "artifacts": [{"path": str(f.relative_to(root)), "sha256": sha256(f), "bytes": f.stat().st_size}
                            for f in [*(output / (name + ".parquet") for name in tables),
                                      output / "market_research.db", output / "feature_contract.json"]]}
    (output / "dataset_manifest.json").write_text(json.dumps(sealed, ensure_ascii=False, indent=2))
    return contract
