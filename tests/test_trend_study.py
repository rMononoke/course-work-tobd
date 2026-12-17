import unittest
import numpy as np
import pandas as pd
from src.trend_study import signals, EXTRA, REG


class TrendTiming(unittest.TestCase):
    def setUp(self):
        c = pd.Series(100+np.arange(100)*.3)
        self.g = pd.DataFrame(dict(TRADEDATE=pd.date_range('2024-01-01',periods=100),
            CLOSE=c,HIGH=c+1,LOW=c-1,ohlc_suspect=False,bb_mid=c.rolling(20).mean(),
            bb_upper=c+2,bb_lower=c-2,breakout_up=0,breakout_down=0,squeeze=False))

    def test_future_and_event_day(self):
        a = signals(self.g)
        self.g.loc[80:,['HIGH','LOW','CLOSE','bb_mid']] *= 2
        b = signals(self.g)
        pd.testing.assert_frame_equal(a.loc[:79,EXTRA],b.loc[:79,EXTRA])
        pd.testing.assert_series_equal(a.loc[80,REG],b.loc[80,REG])
        self.assertEqual(a.regime.iloc[80], 'Бычий')

    def test_scale_invariance(self):
        self.g.loc[80,'breakout_up'] = 1
        self.g.loc[80,'CLOSE'] += 3
        self.g.loc[80,'HIGH'] += 3
        a = signals(self.g)
        self.g[['HIGH','LOW','CLOSE','bb_mid','bb_upper','bb_lower']] *= 9
        b = signals(self.g)
        self.assertTrue(0 < a.angle.iloc[80] <= 90)
        np.testing.assert_allclose(a[['angle','strength']],b[['angle','strength']],atol=1e-10)
