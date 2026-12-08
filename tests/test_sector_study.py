import unittest
import numpy as np
import pandas as pd
from src.sector_study import prepare_indices,FEATURES,FOLDS
from src.research_models import split


class SectorTimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=prepare_indices()

    def test_feature_invariance_to_future(self):
        for sec,g in self.data.groupby('SECID'):
            g=g.sort_values('TRADEDATE')
            cutoff=g.TRADEDATE.iloc[450]
            # Пересчитываем индикаторы на сокращённой исходной истории.
            import tempfile
            from pathlib import Path
            raw=pd.read_parquet('data/raw/sector_indices.parquet')
            raw.TRADEDATE=pd.to_datetime(raw.TRADEDATE)
            with tempfile.TemporaryDirectory() as tmp:
                file=Path(tmp)/'short.parquet'
                raw[raw.TRADEDATE.le(cutoff)].to_parquet(file)
                short=prepare_indices(path=file)
            cols=['bw','pct','bw_percentile','squeeze_entry','breakout_up','breakout_down','walk_up','walk_down','v20','atr_pct','rsi','value_ratio']+[x for x in FEATURES if x.startswith('MOEX')]
            a=g[g.TRADEDATE.le(cutoff)].reset_index(drop=True)
            b=short[short.SECID.eq(sec)].reset_index(drop=True)
            pd.testing.assert_frame_equal(a[cols],b[cols])

    def test_target_and_unique_dates(self):
        self.assertFalse(self.data.duplicated(['SECID','TRADEDATE']).any())
        for start,stop in FOLDS:
            panel=self.data.dropna(subset=FEATURES+['end10','future_var10']).rename(columns={'end10':'end'})
            tr,te=split(panel,start,stop)
            self.assertLess(tr.end.max(),te.TRADEDATE.min())
            self.assertEqual(len(set(tr.TRADEDATE)&set(te.TRADEDATE)),0)

    def test_suspect_ohlc_masked_without_changing_close(self):
        row=self.data[(self.data.SECID=='MOEXIT') & (self.data.TRADEDATE==pd.Timestamp('2025-03-14'))]
        self.assertEqual(len(row),1)
        self.assertTrue(row.ohlc_suspect.iloc[0])
        self.assertEqual(row.CLOSE.iloc[0],2610.12)
        self.assertTrue(pd.isna(row.atr_pct.iloc[0]))
        self.assertTrue(pd.isna(row.false_up.iloc[0]))
        following=self.data[(self.data.SECID=='MOEXIT') & (self.data.TRADEDATE>=pd.Timestamp('2025-03-14'))].head(15)
        self.assertTrue(following.atr_pct.iloc[:14].isna().all())
        self.assertTrue(pd.notna(following.atr_pct.iloc[14]))

    def test_future_index_return_does_not_change_past_signal(self):
        from pathlib import Path
        import tempfile
        raw=pd.read_parquet('data/raw/sector_indices.parquet')
        raw.TRADEDATE=pd.to_datetime(raw.TRADEDATE)
        cutoff=pd.Timestamp('2025-05-01')
        raw.loc[raw.TRADEDATE.gt(cutoff),'CLOSE'] *= 1.4
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/'altered.parquet'
            raw.to_parquet(file)
            altered=prepare_indices(path=file)
        cols=['SECID','TRADEDATE']+FEATURES+['squeeze_entry','false_up','false_down']
        expected=self.data[self.data.TRADEDATE.le(cutoff)][cols].reset_index(drop=True)
        actual=altered[altered.TRADEDATE.le(cutoff)][cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(expected,actual)
