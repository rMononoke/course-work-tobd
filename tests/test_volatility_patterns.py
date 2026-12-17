"""Проверки времени доступности волатильных паттернов и прогнозов."""
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.band_experiment import partitions
from src.sector_study import prepare_indices
from src.volatility_forecast import FEATURES, forecast_frame, garch_filter, garch_future
from src.volatility_patterns import (
    METHODS, STOCK_DAILY, STOCK_HOURLY, event_pairs, historical_quantile, index_volatility,
    stock_intraday, stock_shocks,
)


class VolatilityPatternTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = prepare_indices()
        cls.cutoff = pd.Timestamp('2025-08-01')

    def test_detector_threshold_excludes_current_observation(self):
        values = pd.Series(np.arange(121, dtype=float))
        values.iloc[-1] = -10000
        self.assertAlmostEqual(historical_quantile(values, .10).iloc[-1], 11.9)
        self.assertTrue(historical_quantile(values, .10).iloc[:-1].isna().all())

    def test_daily_flags_and_yang_zhang_do_not_read_future(self):
        past = self.panel.TRADEDATE.le(self.cutoff)
        changed = self.panel.copy()
        changed.loc[~past, ['OPEN', 'HIGH', 'LOW', 'CLOSE', 'bw', 'v20', 'ret1']] *= 4
        selected = ['SECID', 'TRADEDATE', 'common_ready', 'yz_open_share', 'yz_over_close']
        selected += [f'{name}{suffix}' for name in METHODS
                     for suffix in ['', '_low', '_high', '_entry', '_low_threshold', '_high_threshold']]
        full = index_volatility(self.panel)
        expected = full.loc[full.TRADEDATE.le(self.cutoff), selected].reset_index(drop=True)
        for data in [self.panel.loc[past], changed]:
            computed = index_volatility(data)
            actual = computed.loc[computed.TRADEDATE.le(self.cutoff), selected].reset_index(drop=True)
            assert_frame_equal(expected, actual)

    def test_matching_outcomes_end_before_event(self):
        frame = index_volatility(self.panel)
        pairs, counts = event_pairs(frame)
        self.assertGreater(len(pairs), 0)
        self.assertTrue(pairs.control_end.lt(pairs.date).all())
        self.assertEqual(counts.dates.nunique(), 1)
        self.assertTrue(pairs.groupby(['sector', 'method']).size().gt(0).all())

    def test_hourly_measures_are_invariant_to_future_bars(self):
        daily = pd.read_parquet('data/processed/unified_daily.parquet', columns=STOCK_DAILY).query("SECID == 'SBER'")
        hourly = pd.read_parquet('data/processed/moex_hourly.parquet', columns=STOCK_HOURLY).query("SECID == 'SBER'")
        full = stock_shocks(stock_intraday(daily, hourly))[0]
        short = stock_shocks(stock_intraday(daily[daily.TRADEDATE.le(self.cutoff)],
                                          hourly[hourly.TRADEDATE.le(self.cutoff)]))[0]
        assert_frame_equal(full.loc[full.TRADEDATE.le(self.cutoff)].reset_index(drop=True), short)
        ready = full.loc[full.eligible]
        self.assertTrue(ready.hours.eq(8).all())
        self.assertTrue(ready.actual_first_date.eq(ready.TRADEDATE).all())
        np.testing.assert_allclose(ready.intraday_var, ready.up + ready.down)

    def test_outcome_purge_and_garch_recursion(self):
        frame = forecast_frame(index_volatility(self.panel))
        for train, valid in partitions(frame)[0]:
            self.assertLess(frame.iloc[train].end10.max(), frame.iloc[valid].TRADEDATE.min())
            self.assertTrue(frame.iloc[valid].groupby('TRADEDATE').SECID.nunique().eq(5).all())
        self.assertFalse(any(c.startswith(('future', 'end')) for cols in FEATURES.values() for c in cols))
        omega, alpha, beta = .2, .15, .7
        self.assertTrue(np.allclose(garch_filter(np.array([1., 4., 9.]), omega, alpha, beta, 2.),
                                    [2., 1.75, 2.025]))
        returns = np.linspace(-.04, .03, 30)
        parameters = [omega, alpha, beta]
        forecast = garch_future(returns, parameters, backcast=2.)
        np.testing.assert_allclose(forecast[:15], garch_future(returns[:15], parameters, backcast=2.))
