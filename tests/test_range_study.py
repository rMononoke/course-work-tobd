"""Проверки доступности пробоев и состава выборки на дату сигнала."""
import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

from src.band_experiment import design, partitions
from src.range_study import STOCK_COLUMNS, prepare_stock_ranges, range_features
from src.sector_study import prepare_indices


class RangeStudyTests(unittest.TestCase):
    def test_stock_window_resets_at_new_segment_or_ticker(self):
        dates = pd.date_range('2025-01-01', periods=44)
        data = pd.DataFrame(dict(SECID='A', SECTOR_CODE='X', TRADEDATE=dates,
                                 CLOSE=range(1, 45), SEGMENT_ID=[0]*21 + [1]*23,
                                 ORIGINAL_SECID=['A']*42 + ['B']*2))
        ready = prepare_stock_ranges(data).query('range_ready')
        self.assertEqual(list(ready.TRADEDATE), [dates[20], dates[41]])
        self.assertTrue(ready.range_up.all())
        self.assertEqual(list(ready.range_upper), [20, 41])

    def test_range_features_and_stock_coverage_are_prefix_invariant(self):
        cutoff = pd.Timestamp('2025-08-01')
        panel = prepare_indices()
        stocks = pd.read_parquet('data/processed/unified_daily.parquet', columns=STOCK_COLUMNS)
        for data, process in ((stocks, prepare_stock_ranges),
                              (panel, lambda x: range_features(x, ['SECID']))):
            before = data.TRADEDATE.le(cutoff)
            changed = data.copy()
            changed.loc[~before, 'CLOSE'] *= 10
            full = process(data).query('TRADEDATE <= @cutoff').reset_index(drop=True)
            assert_frame_equal(full, process(data.loc[before]).reset_index(drop=True))
            assert_frame_equal(full, process(changed).query('TRADEDATE <= @cutoff').reset_index(drop=True))

    def test_three_feature_sets_share_purged_calendar(self):
        frame, feature_groups = design(prepare_indices(), compare_range=True)
        self.assertEqual(list(feature_groups), ['risk', 'own', 'range'])
        self.assertTrue(frame.groupby('TRADEDATE').SECID.nunique().eq(5).all())
        for train, valid in partitions(frame)[0]:
            self.assertLess(frame.iloc[train].end10.max(), frame.iloc[valid].TRADEDATE.min())
        for columns in feature_groups.values():
            self.assertFalse(any(c.startswith(('future', 'end')) for c in columns))
