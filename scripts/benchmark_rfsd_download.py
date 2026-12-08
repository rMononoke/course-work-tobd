"""Измерение полной загрузки трёх файлов RFSD в отдельную временную папку."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from datetime import datetime,timezone
import hashlib,json,requests
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/results_2_5/rfsd_download.json'
rows=[]
with TemporaryDirectory(prefix='rfsd-download-') as tmp:
 for year in (2023,2024,2025):
  path=Path(tmp)/f'{year}.parquet'
  url=f'https://huggingface.co/datasets/irlspbru/RFSD/resolve/main/RFSD/year={year}/part-0.parquet'
  print('Загрузка RFSD за',year,flush=True)
  record={'year':year,'status':'running'}
  t=perf_counter()
  try:
   with requests.get(url,stream=True,timeout=(30,180)) as response:
    record['http_status']=response.status_code; response.raise_for_status()
    count=0;digest=hashlib.sha256()
    with path.open('wb') as f:
     for chunk in response.iter_content(chunk_size=1024*1024):
      if chunk:f.write(chunk);digest.update(chunk);count+=len(chunk)
   record.update(status='complete',seconds=perf_counter()-t,bytes=count,sha256_download=digest.hexdigest())
   t2=perf_counter(); h=hashlib.sha256()
   with (ROOT/f'RFSD/year={year}/part-0.parquet').open('rb') as f:
    while chunk:=f.read(1024*1024):h.update(chunk)
   record['verify_seconds']=perf_counter()-t2
   record['matches_project_snapshot']=h.hexdigest()==record['sha256_download']
   print(year,round(record['seconds'],2),'с,',round(count/1024**2,1),'МиБ; совпадает:',record['matches_project_snapshot'],flush=True)
  except (requests.RequestException,OSError) as exc:
   record.update(status='failed',seconds=perf_counter()-t,error_type=type(exc).__name__)
   print(year,'не удалось получить:',type(exc).__name__,flush=True)
  rows.append(record)
  OUT.write_text(json.dumps({'updated_utc':datetime.now(timezone.utc).isoformat(),'files':rows},ensure_ascii=False,indent=2))
