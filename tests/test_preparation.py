import unittest
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from src.prepare import unique_or_equal, ffd_series, build_front_month, dense_news
from src.oilprice import fetch_urals


class PreparationTests(unittest.TestCase):
    def test_conflicting_duplicates_are_not_silently_discarded(self):
        frame = pd.DataFrame({"key": [1, 1], "close": [10., 11.]})
        with self.assertRaises(ValueError):
            unique_or_equal(frame, ["key"], ["close"])

    def test_ffd_share_units_cancel(self):
        # Numerical unit test, not a financial dataset or empirical research result.
        s = pd.Series(np.arange(1., 100.))
        np.testing.assert_allclose(ffd_series(s), ffd_series(s * 5000), atol=1e-12)

    def test_roll_return_uses_same_contract(self):
        raw = pd.DataFrame({"TRADEDATE": ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02"],
                            "SECID": ["A", "B", "A", "B"], "SETTLEPRICE": [100., 110., 101., 111.],
                            "VOLUME": [100, 10, 10, 100], "OPENPOSITION": [1, 1, 1, 1]})
        out = build_front_month(raw, "X")
        self.assertAlmostEqual(out.X_FUT_RET_1D.iloc[-1], np.log(111 / 110))
        self.assertEqual(out.X_FUT_ROLL.iloc[-1], 1)

    def test_empty_day_is_inserted_before_lag(self):
        cal = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"])
        agg = pd.DataFrame({"TRADEDATE": cal[[0, 2]], "NEWS": [5., 8.]})
        out = dense_news(agg, cal)
        self.assertEqual(out.NEWS_LAG1.iloc[-1], 0.)

    def test_source_timezone_does_not_shift_naive_moscow_hours(self):
        from src.update import source_dates
        naive = pd.DataFrame({"begin": ["2026-01-05 23:30:00"]})
        aware = pd.DataFrame({"DT": ["2026-01-05T00:00:00+03:00"]})
        self.assertEqual(source_dates(naive).iloc[0].date().isoformat(), "2026-01-05")
        self.assertEqual(source_dates(aware).iloc[0], pd.Timestamp("2026-01-05"))

    def test_oilprice_pagination_and_utc(self):
        import os
        from unittest.mock import patch
        class Response:
            status_code = 200
            def __init__(self, page): self.page = page
            def raise_for_status(self): pass
            def json(self):
                # Only protocol fixtures; these values never enter project artifacts.
                return {"data": {"prices": [{"created_at": f"2026-01-0{self.page}T00:00:00Z", "price": 50.}],
                                 "pagination": {"total_pages": 2}}}
        class Session:
            def get(self, url, headers, params, timeout): return Response(params["page"])
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"OILPRICE_API_TOKEN": "unit-test-only"}):
            root = Path(td); (root / "data/raw").mkdir(parents=True)
            frame, status = fetch_urals(root, "2026-01-01", "2026-01-02", session=Session())
            self.assertEqual(len(frame), 2)
            self.assertIsNone(frame.TRADEDATE.dt.tz)
            self.assertEqual(status["pages"], 2)


if __name__ == "__main__":
    unittest.main()
