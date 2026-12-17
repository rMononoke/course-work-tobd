"""Измеряет исполнение каждой ячейки 2.2–2.4 на снимках в изолированной копии."""
from pathlib import Path
import sys, os, json, time, tempfile, shutil
from datetime import datetime, timezone
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/results_2_5'; OUT.mkdir(parents=True,exist_ok=True)
FILES=['2.2_Аналитический_портрет_данных.ipynb','2.3_Подготовка_очистка_и_слияние_данных.ipynb','2.4_Паттерны_и_модели.ipynb']
# Названия отражают фактическое содержимое ячеек; вложенные операции не суммируются второй раз.
LABELS={
 '2.2':{1:'Импорт библиотек и параметры',3:'Чтение снимков, контрольные суммы и профили',4:'Вывод сведений об источниках',6:'Отчётность RFSD по годам и график',7:'Вывод RFSD',9:'Проверка котировок и график отраслей',10:'Вывод по котировкам',12:'Профили макроданных',14:'Профиль новостей и график',16:'Итог источников'},
 '2.3':{1:'Импорт библиотек и параметры',3:'Проверка снимков, очистка и слияние',5:'Проверка 1D и 60m',6:'Вывод сверки',8:'Отраслевой EDA, графики и ADF',9:'Вывод EDA',11:'RFSD, корреляции и графики',12:'Вывод макроанализа',14:'TF-IDF, SVD и графики новостей',15:'Вывод по новостям',17:'Запись Parquet, SQLite и проверки',19:'Сравнение форматов хранения',21:'Регрессионные проверки и повтор сборки',22:'Итог подготовки'},
 '2.4':{1:'Подготовка индексов, трёх оценок и графика динамики',
        3:'Контроль OHLC и отдельные графики детекторов',
        5:'Сравнение покрытия полос ±1σ, ±2σ и ±3σ',
        8:'Сжатия, подбор контроля, bootstrap и графики',
        10:'Устойчивость волатильности и длительность режимов',
        12:'Часовые всплески, полудисперсии и графики',
        14:'Пробои диапазона и участие акций',
        16:'Optuna, HAR, GARCH, интервалы QLIKE и графики',
        18:'K-means и профили совместных состояний',
        20:'Режимы, проверка признаков и бустинг с трендом',
        22:'Длительность и переходы режимов, графики',
        24:'Углы выходов, участие акций и примеры',
        26:'Интервалы, отрасли и графики моделей',
        28:'Пять проверок различий между группами',
        30:'Формирование вывода'},
}
with tempfile.TemporaryDirectory(prefix='coursework_benchmark_') as tmp:
 work=Path(tmp)/'project'; work.mkdir(); (work/'data').mkdir(); (work/'data/quality').mkdir();
 for env_key, directory in [('IPYTHONDIR', 'ipython'), ('MPLCONFIGDIR', 'matplotlib'),
                             ('JUPYTER_RUNTIME_DIR', 'runtime')]:
  (Path(tmp)/directory).mkdir()
  os.environ[env_key] = str(Path(tmp)/directory)
 for name in ['src','RFSD']:
  (work/name).symlink_to(ROOT/name,target_is_directory=(ROOT/name).is_dir())
 (work/'data/raw').symlink_to(ROOT/'data/raw',target_is_directory=True)
 log=OUT/'notebook_cell_measurements.jsonl'; log.write_text('')
 reports=[]
 for path in FILES:
  stage=path[:3]; n=nbformat.read(ROOT/path,4); starts={}; rows=[]
  expected = {i for i, cell in enumerate(n.cells) if cell.cell_type == 'code'}
  if set(LABELS[stage]) != expected:
   raise ValueError(f'Подписи замеров {stage} не соответствуют ячейкам ноутбука')
  for cell in n.cells:
   if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None
  def on_start(cell,cell_index,**kwargs):
   starts[cell_index]=time.perf_counter();print(f'{stage}: ячейка {cell_index} — {LABELS.get(stage,{}).get(cell_index,"расчёт")}',flush=True)
  def on_done(cell,cell_index,**kwargs):
   seconds=time.perf_counter()-starts[cell_index]
   row={'stage':stage,'cell_index':cell_index,'label':LABELS.get(stage,{}).get(cell_index,'расчёт'), 'seconds':seconds}
   rows.append(row)
   with log.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
  print('НАЧАЛО',stage,flush=True);start=time.perf_counter(); started_utc=datetime.now(timezone.utc).isoformat()
  client=NotebookClient(n,timeout=1800,iopub_timeout=180,kernel_name='kr_tobd',allow_errors=False,
      resources={'metadata':{'path':str(work)}},on_cell_execute=on_start,on_cell_executed=on_done)
  try:
   client.execute()
   elapsed=time.perf_counter()-start
   assert all(c.execution_count is not None for c in n.cells if c.cell_type=='code')
   assert not any(o.output_type=='error' for c in n.cells for o in c.get('outputs',[]))
   if stage=='2.3':
    shutil.copy2(work/'data/quality/pipeline_timings.json',OUT/'pipeline_internal_timings.json')
    shutil.copy2(work/'data/quality/storage_benchmark.csv',OUT/'storage_compare_23.csv')
   if stage=='2.4':
    forecast = work/'data/results_2_4/sector_indices/volatility_study/forecast'
    for name, output_name in [('search.csv','volatility_search_timings.csv'),
                              ('fit_timings.csv','volatility_fit_timings.csv'),
                              ('metrics.csv','volatility_metrics.csv')]:
     import pandas as pd
     trends=forecast.parent/'trends'
     if name=='metrics.csv':
      extra=pd.read_csv(trends/'comparison.csv').rename(columns={'Индекс':'sector','trend':'qlike'})
      extra['sector']=extra.sector.replace({'Все':'ALL'})
      extra=extra[['sector','dates','qlike']].assign(model='trend')
     else:
      extra=pd.read_csv(trends/name)
     pd.concat([pd.read_csv(forecast/name),extra],ignore_index=True).to_csv(OUT/output_name,index=False)
   reports.append({'stage':stage,'status':'ok','wall_seconds':elapsed,'code_cell_seconds':sum(r['seconds'] for r in rows),'cells':len(rows),'started_utc':started_utc,'finished_utc':datetime.now(timezone.utc).isoformat()})
   print('ГОТОВО',stage,round(elapsed,2),'секунд',flush=True)
  except Exception as e:
   reports.append({'stage':stage,'status':'failed','wall_seconds':time.perf_counter()-start,'error':str(e)[-2000:],'started_utc':started_utc,'finished_utc':datetime.now(timezone.utc).isoformat()})
   print('ОШИБКА',stage,type(e).__name__,str(e)[-500:],flush=True)
   raise
  finally:
   (OUT/'notebook_run_status.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2))
