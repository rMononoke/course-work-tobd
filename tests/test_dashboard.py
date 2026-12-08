"""Проверка поведения дашборда при изменении фильтров."""
from datetime import date
import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

class DashboardTests(unittest.TestCase):
    def test_dashboard_and_filters(self):
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'dashboard/app.py'),default_timeout=30).run()
        self.assertEqual(len(app.exception),0)
        self.assertEqual(len(app.tabs),6)
        self.assertEqual(len(app.get('plotly_chart')),12)
        app.multiselect[0].set_value(['MOEXFN'])
        app.date_input[0].set_value((date(2024,1,1),date(2024,12,31)))
        app.run()
        self.assertEqual(len(app.exception),0)
        self.assertEqual(app.metric[0].value,'1')
        self.assertTrue(any('Нет прогнозов' in info.value for info in app.info))
        app.multiselect[0].set_value([]).run()
        self.assertEqual(len(app.exception),0)
        self.assertTrue(any('хотя бы одну' in info.value for info in app.info))

if __name__=='__main__': unittest.main()
