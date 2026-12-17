"""Проверки реальных измерений и их изоляции."""
from pathlib import Path
import unittest
import json
from src.full_benchmark_audit import api_equity_coverage, compare_raw_snapshots

ROOT=Path(__file__).resolve().parents[1]
class FullBenchmarkTests(unittest.TestCase):
    def test_api_download_covers_study_universe(self):
        data=api_equity_coverage(ROOT)
        self.assertEqual(len(data),45)
        self.assertEqual(data.тикер.nunique(),45)
        self.assertTrue(data.дневных_строк.gt(0).all())
        self.assertTrue(data.часовых_строк.gt(0).all())

    def test_snapshot_comparison_separates_legacy_files(self):
        data=compare_raw_snapshots(ROOT)
        self.assertTrue(data.loc[data.файл.eq('moex_daily_45_ext.parquet'),'оба_файла_доступны'].all())
        self.assertTrue(data.loc[data.файл.eq('news_rbc.parquet'),'роль'].str.contains('дополнительный').all())

    def test_network_log_has_no_credentials_or_urls(self):
        status=json.loads((ROOT/'data/results_2_5/network_status.json').read_text())
        self.assertEqual(status['status'],'complete')
        with (ROOT/'data/results_2_5/network_requests.jsonl').open() as f:
            record=json.loads(next(f))
        self.assertEqual(set(record),{'group','method','seconds','http_status','bytes','exception'})
        self.assertGreater(record['seconds'],0)

    def test_current_volatility_run_covers_all_six_models(self):
        import pandas as pd
        from src.volatility_forecast import MODELS
        folder = ROOT/'data/results_2_5'
        search = pd.read_csv(folder/'volatility_search_timings.csv')
        fits = pd.read_csv(folder/'volatility_fit_timings.csv')
        metrics = pd.read_csv(folder/'volatility_metrics.csv').query("sector == 'ALL'")
        self.assertEqual(set(search.model), {'risk', 'bands', 'ohlc', 'trend'})
        self.assertTrue(search.trials.eq(60).all())
        self.assertTrue(search.search_seconds.between(0, search.seconds, inclusive='right').all())
        self.assertEqual(set(fits.model), set(MODELS) | {'trend'})
        self.assertTrue(fits.groupby('model').fold.nunique().eq(4).all())
        self.assertTrue(fits.seconds.gt(0).all())
        self.assertEqual(set(metrics.model), set(MODELS) | {'trend'})
        self.assertEqual(metrics.dates.nunique(), 1)

if __name__=='__main__':unittest.main()
