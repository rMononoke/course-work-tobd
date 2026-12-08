"""Сопоставимые операции записи, чтения и одной и той же агрегации."""
from pathlib import Path
import sqlite3
import tempfile
import time
import duckdb
import pandas as pd


def storage_benchmark(hourly, repeats=3):
    data = hourly[["SECID", "close", "volume"]].copy()
    rows = []
    reference = data.groupby("SECID", as_index=False).agg(avg_close=("close", "mean"), sum_volume=("volume", "sum")).sort_values("SECID").reset_index(drop=True)
    with tempfile.TemporaryDirectory(prefix="storage_bench_") as directory:
        directory = Path(directory)
        for fmt in ["CSV", "Parquet", "SQLite"]:
            path = directory / fmt
            t = time.perf_counter()
            if fmt == "CSV": data.to_csv(path, index=False)
            elif fmt == "Parquet": data.to_parquet(path, index=False)
            else:
                with sqlite3.connect(path) as con: data.to_sql("hourly", con, index=False)
            write = time.perf_counter() - t
            reads, aggregates = [], []
            for _ in range(repeats):
                t = time.perf_counter()
                if fmt == "CSV": read = pd.read_csv(path)
                elif fmt == "Parquet": read = pd.read_parquet(path)
                else:
                    with sqlite3.connect(path) as con: read = pd.read_sql("select * from hourly", con)
                reads.append(time.perf_counter() - t)
                t = time.perf_counter()
                if fmt == "SQLite":
                    with sqlite3.connect(path) as con:
                        agg = pd.read_sql("SELECT SECID,AVG(close) avg_close,SUM(volume) sum_volume FROM hourly GROUP BY SECID ORDER BY SECID", con)
                else:
                    # Full end-to-end file read AND identical aggregation for both formats.
                    read = pd.read_csv(path) if fmt == "CSV" else pd.read_parquet(path)
                    agg = read.groupby("SECID", as_index=False).agg(avg_close=("close", "mean"), sum_volume=("volume", "sum")).sort_values("SECID").reset_index(drop=True)
                aggregates.append(time.perf_counter() - t)
                pd.testing.assert_frame_equal(agg, reference, check_dtype=False, rtol=1e-10)
            rows.append({"format": fmt, "rows": len(data), "columns": len(data.columns),
                         "write_seconds": write, "read_all_seconds_median": float(pd.Series(reads).median()),
                         "read_aggregate_seconds_median": float(pd.Series(aggregates).median()), "bytes": path.stat().st_size})
        times = []
        for _ in range(repeats):
            t = time.perf_counter()
            con = duckdb.connect()
            agg = con.execute("SELECT SECID,AVG(close) avg_close,SUM(volume) sum_volume FROM read_parquet(?) GROUP BY SECID ORDER BY SECID", [str(directory / "Parquet")]).df()
            con.close(); times.append(time.perf_counter() - t)
            pd.testing.assert_frame_equal(agg, reference, check_dtype=False, rtol=1e-10)
        rows.append({"format": "DuckDB over same Parquet", "rows": len(data), "columns": len(data.columns),
                     "write_seconds": None, "read_all_seconds_median": None,
                     "read_aggregate_seconds_median": float(pd.Series(times).median()),
                     "bytes": (directory / "Parquet").stat().st_size})
    return pd.DataFrame(rows)
