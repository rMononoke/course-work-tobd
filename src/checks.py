"""Регрессии на реальных снимках: инкремент, усечение будущего, контроль цен."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .prepare import ffd_series
from .pipeline import build_dataset
from .update import truncate_sources, run_incremental_update


def run_regression_checks(root, raw, full):
    results = []
    cutoff = "2026-11-25"
    prefix_sources = truncate_sources(raw, cutoff)
    # This is replay of real cached source rows, not generated financial observations.
    restored, _ = run_incremental_update(
        root, "2026-11-26", sources=prefix_sources,
        fetch_delta=lambda start, end: truncate_sources(raw, end, start), persist=False)
    pd.testing.assert_frame_equal(full.daily, restored.daily, check_dtype=True, rtol=1e-12)
    pd.testing.assert_frame_equal(full.ml, restored.ml, check_dtype=True, rtol=1e-12)
    pd.testing.assert_frame_equal(full.hourly, restored.hourly, check_dtype=True, rtol=1e-12)
    results.append({"check": "real_source_delta_replay_all_columns", "passed": True,
                    "compared_daily_rows": len(full.daily), "compared_daily_columns": len(full.daily.columns)})
    # An earlier prefix proves that future observations do not change past features.
    cutoff = "2025-11-14"
    prefix = build_dataset(truncate_sources(raw, cutoff), end=cutoff)
    expected = full.daily[full.daily.TRADEDATE.le(pd.Timestamp(cutoff))].reset_index(drop=True)
    pd.testing.assert_frame_equal(prefix.daily, expected, check_dtype=True, rtol=1e-11)
    results.append({"check": "future_truncation_invariance", "passed": True, "cutoff": cutoff,
                    "compared_rows": len(expected)})
    close = full.daily[full.daily.SECID.eq("GMKN")].CLOSE.reset_index(drop=True)
    np.testing.assert_allclose(ffd_series(close), ffd_series(close * 100), rtol=1e-11, atol=1e-12)
    results.append({"check": "ffd_independent_of_future_share_unit_scale", "passed": True})
    # Verify known failure case: news at market date t-1, not last issuer trade before a halt.
    market = full.news_aggregates["market"].set_index("TRADEDATE")
    d = full.daily
    expected_lag = d.TRADEDATE.map(market.NEWS_VOL_ALERT_COUNT_LAG1)
    np.testing.assert_allclose(d.NEWS_VOL_ALERT_COUNT_LAG1, expected_lag)
    results.append({"check": "market_lag_after_issuer_halt", "passed": True})
    weekend = full.hourly.CALENDAR_DATE.ne(full.hourly.TRADEDATE)
    assert full.hourly.loc[weekend, "CALENDAR_DATE"].lt(full.hourly.loc[weekend, "TRADEDATE"]).all()
    results.append({"check": "weekend_session_mapping", "passed": True, "hourly_rows": int(weekend.sum())})
    path = Path(root) / "data/quality/regression_checks.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    return pd.DataFrame(results)
