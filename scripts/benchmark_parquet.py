"""Полное чтение каждого исходного и итогового Parquet без перезаписи данных."""
from pathlib import Path
from time import perf_counter
import gc,json
import pyarrow as pa
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/results_2_5'; OUT.mkdir(parents=True,exist_ok=True)
paths=[('Исходные снимки 2.2',p) for p in sorted((ROOT/'data/raw').glob('*.parquet'))]
paths += [('RFSD',p) for p in sorted((ROOT/'RFSD').glob('year=*/part-0.parquet'))]
paths += [('Витрины 2.3',p) for p in sorted((ROOT/'data/processed').glob('*.parquet'))]
study = ROOT/'data/results_2_4/sector_indices'
current = [study/'sector_daily.parquet', study/'joint_states.parquet',
           *sorted((study/'range_study').rglob('*.parquet')),
           *sorted((study/'volatility_study').rglob('*.parquet'))]
paths += [('Результаты 2.4', p) for p in current]
paths += [('Предыдущие расчёты 2.4', p) for p in sorted(study.rglob('*.parquet')) if p not in current]
rows=[]
for group,p in paths:
 print('Чтение:',str(p.relative_to(ROOT)),flush=True)
 t=perf_counter()
 try:
  table=pq.ParquetFile(p).read(); elapsed=perf_counter()-t
  row={'группа':group,'файл':str(p.relative_to(ROOT)),'строк':table.num_rows,'столбцов':table.num_columns,
       'байт_на_диске':p.stat().st_size,'секунд':elapsed,'статус':'успех'}
  del table
 except Exception as e:
  row={'группа':group,'файл':str(p.relative_to(ROOT)),'секунд':perf_counter()-t,'статус':type(e).__name__}
 rows.append(row)
 (OUT/'parquet_read_measurements.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
 gc.collect()
 pa.default_memory_pool().release_unused()
print('Файлов:',len(rows),'ошибок:',sum(x['статус']!='успех' for x in rows),flush=True)
