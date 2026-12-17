"""Проверки актуальных разрезов и фильтров дашборда."""

from datetime import date
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_dashboard_and_filters(self):
        app_path = Path(__file__).resolve().parents[1]/'dashboard/app.py'
        app = AppTest.from_file(str(app_path), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs), 8)
        self.assertGreaterEqual(len(app.get('plotly_chart')), 16)
        self.assertIn('Часовые всплески', [tab.label for tab in app.tabs])
        self.assertIn('GARCH(1,1)', app.multiselect(key='forecast_models').options)

        self.assertIn('Бустинг · тренд и углы', app.multiselect(key='forecast_models').options)
        app.selectbox(key='regime_filter').select('Флэт').run()
        self.assertFalse(app.exception)
        app.selectbox(key='detector').select('Волатильность Yang–Zhang').run()
        self.assertFalse(app.exception)
        for label in ('Горизонт, торговых сессий',
                      'Акция для графика часовой волатильности', 'Эпизод для просмотра'):
            widget = next(item for item in app.selectbox if item.label == label)
            widget.select_index(0 if label.startswith('Горизонт') else 1).run()
            self.assertFalse(app.exception)

        app.multiselect(key='sectors').set_value(['MOEXFN'])
        app.date_input[0].set_value((date(2024, 1, 1), date(2024, 12, 31)))
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, '1')
        self.assertTrue(any('Нет прогнозов' in info.value for info in app.info))

        app.multiselect(key='sectors').set_value([]).run()
        self.assertFalse(app.exception)
        self.assertTrue(any('хотя бы одну' in info.value for info in app.info))

    def test_period_before_detector_warmup(self):
        app_path = Path(__file__).resolve().parents[1]/'dashboard/app.py'
        app = AppTest.from_file(str(app_path), default_timeout=30).run()
        app.date_input[0].set_value((date(2023, 11, 27), date(2023, 12, 15))).run()
        self.assertFalse(app.exception)
        self.assertTrue(any('нет дат, пригодных' in info.value for info in app.info))
