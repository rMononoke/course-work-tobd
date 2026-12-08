"""Проверки отраслевой панели, перекрывающихся исходов и чужих полос."""
import unittest

import numpy as np
import pandas as pd

from src.band_experiment import BANDS, RISK, design, partitions
from src.config import SECTOR_NAMES
from src.sector_study import prepare_indices


class BandExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = prepare_indices()
        cls.frame, cls.groups = design(cls.panel)

    def test_feature_sets_and_four_other_indices(self):
        self.assertEqual(self.groups['risk'], RISK)
        self.assertEqual(self.groups['own'], RISK + BANDS)
        self.assertEqual(len(self.groups['peers']), 28)
        last = self.frame.TRADEDATE.max()
        day = self.panel[self.panel.TRADEDATE.eq(last)]
        for row in self.frame[self.frame.TRADEDATE.eq(last)].to_dict('records'):
            peers = day[day.SECID.ne(row['SECID'])].sort_values(['bw','SECID'])
            for rank, (_, peer) in enumerate(peers.iterrows(), 1):
                for col in BANDS:
                    self.assertEqual(row[f'peer{rank}_{col}'], peer[col])

    def test_purge_and_common_calendar(self):
        for train, valid in partitions(self.frame)[0]:
            t, v = self.frame.iloc[train], self.frame.iloc[valid]
            self.assertLess(t.end10.max(), v.TRADEDATE.min())
            for subset in [t, v]:
                self.assertTrue(subset.groupby('TRADEDATE').SECID.nunique().eq(len(SECTOR_NAMES)).all())

    def test_future_changes_preserve_peer_features(self):
        cutoff = pd.Timestamp('2025-08-01')
        changed = self.panel.copy()
        changed.loc[changed.TRADEDATE.gt(cutoff), 'bw'] *= 1.7
        changed['future_var10'] *= 2
        after, _ = design(changed)
        before = self.frame.TRADEDATE.le(cutoff)
        np.testing.assert_array_equal(self.frame.loc[before,self.groups['peers']].to_numpy(float),
                                      after.loc[before,self.groups['peers']].to_numpy(float))
