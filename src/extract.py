"""Загрузка/чтение единых исходных снимков для этапов 2.2 и 2.3."""
from __future__ import annotations
import io
import json
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from .config import *
from .oilprice import fetch_urals, load_project_env

def load_sources(root: Path, *, refresh: bool = False, start: str = DATE_FROM,
                 end: str = DATE_TILL, include_oil: bool = True):
    root = Path(root).resolve()
    load_project_env(root)
    DATE_FROM, DATE_TILL = start, end
    CBR_FROM = (pd.Timestamp(start) - pd.Timedelta(days=3)).strftime("%d/%m/%Y")
    CBR_TILL = pd.Timestamp(end).strftime("%d/%m/%Y")
    RAW_DIR = str(root / "data/raw")
    Path(RAW_DIR).mkdir(parents=True, exist_ok=True)
    REFRESH_RAW = refresh
    timings = {}
    session = requests.Session()
    retry_cfg = Retry(
        total=5,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
    )
    adapter = HTTPAdapter(max_retries=retry_cfg, pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    def get_json_retry(url, params=None, retries=5):
        for attempt in range(retries):
            try:
                resp = session.get(url, params=params, timeout=30)
                resp.raise_for_status()
                return resp.json()
            except requests.exceptions.RequestException:
                if attempt == retries - 1:
                    raise
                time.sleep(0.5 * (attempt + 1))


    def save_raw_parquet(df, filename):
        df_copy = df.copy()
        for col in df_copy.columns:
            if df_copy[col].dtype == "object" and df_copy[col].isna().all():
                df_copy[col] = df_copy[col].astype("float64")
        df_copy.to_parquet(os.path.join(RAW_DIR, filename), index=False)


    def fetch_moex_paginated(base_url, block_name, params=None):
        rows_all, columns, start = [], None, 0
        base_params = dict(params or {})
        base_params["iss.meta"] = "off"
        while True:
            block = get_json_retry(base_url, {**base_params, "start": start})[block_name]
            if columns is None:
                columns = block["columns"]
            data = block["data"]
            if not data:
                break
            rows_all.extend(data)
            start += len(data)
        return pd.DataFrame(rows_all, columns=columns)


    t0 = time.perf_counter()

    # 1. Базовые таблицы акций и индексов (с учетом 1:1 цепочек редомициляции)
    ext_files = ["moex_securities.parquet", "moex_daily_45_ext.parquet", "moex_hourly_45_ext.parquet", "sector_indices.parquet", "imoex.parquet", "rvi.parquet"]
    if not REFRESH_RAW and all(os.path.exists(os.path.join(RAW_DIR, f)) for f in ext_files):
        df_moex_sec_raw = pd.read_parquet(os.path.join(RAW_DIR, "moex_securities.parquet"))
        df_moex_daily_raw = pd.read_parquet(os.path.join(RAW_DIR, "moex_daily_45_ext.parquet"))
        df_moex_hourly_raw = pd.read_parquet(os.path.join(RAW_DIR, "moex_hourly_45_ext.parquet"))
        df_sector_idx_raw = pd.read_parquet(os.path.join(RAW_DIR, "sector_indices.parquet"))
        df_imoex_raw = pd.read_parquet(os.path.join(RAW_DIR, "imoex.parquet"))
        df_rvi_raw = pd.read_parquet(os.path.join(RAW_DIR, "rvi.parquet"))
        stocks_mode = "кэш data/raw/ (45 акций + цепочки)"
    else:
        sec_json = get_json_retry("https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/securities.json", {"iss.meta": "off"})
        df_moex_sec_raw = pd.DataFrame(sec_json["securities"]["data"], columns=sec_json["securities"]["columns"])

        daily_frames, hourly_frames = [], []
        for sec_code, tickers in SECTOR_TICKERS.items():
            for ticker in tickers:
                chain_list = [REDOMICILIATION_CHAINS[ticker], ticker] if ticker in REDOMICILIATION_CHAINS else [ticker]
                for raw_tkr in chain_list:
                    d_t = fetch_moex_paginated(
                        f"https://iss.moex.com/iss/history/engines/stock/markets/shares/boards/TQBR/securities/{raw_tkr}.json",
                        "history", {"from": DATE_FROM, "till": DATE_TILL},
                    )
                    if not d_t.empty:
                        d_t["CANONICAL_SECID"] = ticker
                        d_t["SECTOR_CODE"] = sec_code
                        d_t["SECTOR_NAME"] = SECTOR_NAMES[sec_code]
                        daily_frames.append(d_t)

                    h_t = fetch_moex_paginated(
                        f"https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/securities/{raw_tkr}/candles.json",
                        "candles", {"from": DATE_FROM, "till": DATE_TILL, "interval": 60},
                    )
                    if not h_t.empty:
                        h_t["SECID"] = raw_tkr
                        h_t["CANONICAL_SECID"] = ticker
                        h_t["SECTOR_CODE"] = sec_code
                        hourly_frames.append(h_t)

        df_moex_daily_raw = pd.concat(daily_frames, ignore_index=True)
        df_moex_hourly_raw = pd.concat(hourly_frames, ignore_index=True)

        sec_idx_frames = [
            fetch_moex_paginated(f"https://iss.moex.com/iss/history/engines/stock/markets/index/boards/{board}/securities/{sec_code}.json", "history", {"from": DATE_FROM, "till": DATE_TILL})
            for sec_code, board in SECTOR_INDEX_BOARDS.items()
        ]
        df_sector_idx_raw = pd.concat(sec_idx_frames, ignore_index=True)
        df_imoex_raw = fetch_moex_paginated("https://iss.moex.com/iss/history/engines/stock/markets/index/boards/SNDX/securities/IMOEX.json", "history", {"from": DATE_FROM, "till": DATE_TILL})
        df_rvi_raw = fetch_moex_paginated("https://iss.moex.com/iss/history/engines/stock/markets/index/boards/RTSI/securities/RVI.json", "history", {"from": DATE_FROM, "till": DATE_TILL})

        for fn, fr in [
            ("moex_securities.parquet", df_moex_sec_raw), ("moex_daily_45_ext.parquet", df_moex_daily_raw),
            ("moex_hourly_45_ext.parquet", df_moex_hourly_raw), ("sector_indices.parquet", df_sector_idx_raw),
            ("imoex.parquet", df_imoex_raw), ("rvi.parquet", df_rvi_raw),
        ]:
            save_raw_parquet(fr, fn)
        stocks_mode = "API MOEX ISS (45 акций + цепочки)"

    # 2. Новые источники MOEX + ЦБ + FRED (сырьё, металлы, RGBI, RUSFAR)
    comm_files = ["cbr_fx.parquet", "cbr_keyrate.parquet", "cbr_metals.parquet", "moex_metals.parquet", "moex_rgbi.parquet", "moex_rusfar.parquet", "moex_rugold.parquet", "moex_forts_br.parquet", "moex_forts_ng.parquet", "fred_commodities.parquet", "news_moex.parquet"]
    if not REFRESH_RAW and all(os.path.exists(os.path.join(RAW_DIR, f)) for f in comm_files):
        df_cbr_fx_raw = pd.read_parquet(os.path.join(RAW_DIR, "cbr_fx.parquet"))
        df_cbr_kr_raw = pd.read_parquet(os.path.join(RAW_DIR, "cbr_keyrate.parquet"))
        df_cbr_met_raw = pd.read_parquet(os.path.join(RAW_DIR, "cbr_metals.parquet"))
        df_moex_met_raw = pd.read_parquet(os.path.join(RAW_DIR, "moex_metals.parquet"))
        df_rgbi_raw = pd.read_parquet(os.path.join(RAW_DIR, "moex_rgbi.parquet"))
        df_rusfar_raw = pd.read_parquet(os.path.join(RAW_DIR, "moex_rusfar.parquet"))
        df_rugold_raw = pd.read_parquet(os.path.join(RAW_DIR, "moex_rugold.parquet"))
        df_forts_br_raw = pd.read_parquet(os.path.join(RAW_DIR, "moex_forts_br.parquet"))
        df_forts_ng_raw = pd.read_parquet(os.path.join(RAW_DIR, "moex_forts_ng.parquet"))
        df_fred_raw = pd.read_parquet(os.path.join(RAW_DIR, "fred_commodities.parquet"))
        df_news_moex_raw = pd.read_parquet(os.path.join(RAW_DIR, "news_moex.parquet"))
        macro_mode = "кэш data/raw/"
    else:
        r_d = session.get(f"https://www.cbr.ru/scripts/XML_daily.asp?date_req={CBR_TILL}", timeout=30)
        r_d.raise_for_status()
        daily_root = ET.fromstring(r_d.content)
        valute_meta = {v.attrib["ID"]: {"NumCode": v.findtext("NumCode"), "CharCode": v.findtext("CharCode"), "Currency_Name": v.findtext("Name")} for v in daily_root.findall("Valute") if v.attrib.get("ID") in {"R01235", "R01239", "R01375"}}
        cbr_records = []
        for vid, meta in valute_meta.items():
            r_dyn = session.get(f"https://www.cbr.ru/scripts/XML_dynamic.asp?date_req1={CBR_FROM}&date_req2={CBR_TILL}&VAL_NM_RQ={vid}", timeout=30)
            r_dyn.raise_for_status()
            for rec in ET.fromstring(r_dyn.content).findall("Record"):
                cbr_records.append({"Date": rec.attrib.get("Date"), "Id": rec.attrib.get("Id"), **meta, "Nominal": rec.findtext("Nominal"), "Value": rec.findtext("Value"), "VunitRate": rec.findtext("VunitRate")})
        df_cbr_fx_raw = pd.DataFrame(cbr_records)

        soap_body = f'''<?xml version="1.0" encoding="utf-8"?><soap:Envelope xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xmlns:xsd="http://www.w3.org/2001/XMLSchema" xmlns:soap="http://schemas.xmlsoap.org/soap/envelope/"><soap:Body><KeyRateXML xmlns="http://web.cbr.ru/"><fromDate>{DATE_FROM}T00:00:00</fromDate><ToDate>{DATE_TILL}T23:59:59</ToDate></KeyRateXML></soap:Body></soap:Envelope>'''
        r_kr = session.post("https://www.cbr.ru/DailyInfoWebServ/DailyInfo.asmx", data=soap_body.encode("utf-8"), headers={"Content-Type": "text/xml; charset=utf-8", "SOAPAction": "http://web.cbr.ru/KeyRateXML"}, timeout=30)
        r_kr.raise_for_status()
        df_cbr_kr_raw = pd.DataFrame([{"DT": kr.findtext("DT"), "KeyRate": kr.findtext("Rate")} for kr in ET.fromstring(r_kr.content).findall(".//KR")])

        r_met = session.get(f"https://www.cbr.ru/scripts/xml_metall.asp?date_req1={CBR_FROM}&date_req2={CBR_TILL}", timeout=30)
        r_met.raise_for_status()
        df_cbr_met_raw = pd.DataFrame([{"Date": r.attrib.get("Date"), "Code": r.attrib.get("Code"), "Buy": r.findtext("Buy"), "Sell": r.findtext("Sell")} for r in ET.fromstring(r_met.content).findall("Record")])

        df_moex_met_raw = pd.concat([fetch_moex_paginated(f"https://iss.moex.com/iss/history/engines/currency/markets/selt/boards/CETS/securities/{m}.json", "history", {"from": DATE_FROM, "till": DATE_TILL}) for m in ["GLDRUB_TOM", "SLVRUB_TOM", "PLTRUB_TOM", "PLDRUB_TOM"]], ignore_index=True)
        df_rgbi_raw = fetch_moex_paginated("https://iss.moex.com/iss/history/engines/stock/markets/index/boards/SNDX/securities/RGBI.json", "history", {"from": DATE_FROM, "till": DATE_TILL})
        df_rusfar_raw = fetch_moex_paginated("https://iss.moex.com/iss/history/engines/stock/markets/index/boards/MMIX/securities/RUSFAR.json", "history", {"from": DATE_FROM, "till": DATE_TILL})
        df_rugold_raw = fetch_moex_paginated("https://iss.moex.com/iss/history/engines/stock/markets/index/boards/INPF/securities/RUGOLD.json", "history", {"from": DATE_FROM, "till": DATE_TILL})

        m_codes = list("FGHJKMNQUVXZ")
        br_codes = ["BRZ3"] + [f"BR{m}{y}" for y in (4, 5, 6) for m in m_codes] + ["BRF7"]
        ng_codes = ["NGZ3"] + [f"NG{m}{y}" for y in (4, 5, 6) for m in m_codes] + ["NGF7"]
        df_forts_br_raw = pd.concat([fetch_moex_paginated(f"https://iss.moex.com/iss/history/engines/futures/markets/forts/boards/RFUD/securities/{c}.json", "history", {"from": DATE_FROM, "till": DATE_TILL}) for c in br_codes], ignore_index=True)
        df_forts_ng_raw = pd.concat([fetch_moex_paginated(f"https://iss.moex.com/iss/history/engines/futures/markets/forts/boards/RFUD/securities/{c}.json", "history", {"from": DATE_FROM, "till": DATE_TILL}) for c in ng_codes], ignore_index=True)

        fred_map = {"DCOILBRENTEU": "BRENT_FRED_USD", "PCOPPUSDM": "COPPER_FRED_USD", "PALUMUSDM": "ALUMINUM_FRED_USD", "PNICKUSDM": "NICKEL_FRED_USD", "PIORECRUSDM": "IRON_ORE_FRED_USD"}
        fred_frames = []
        for fid, ind in fred_map.items():
            rf = session.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fid}", timeout=30)
            rf.raise_for_status()
            dff = pd.read_csv(io.StringIO(rf.text))
            dff.columns = ["DATE", "VALUE"]
            dff["SERIES_ID"] = fid
            dff["INDICATOR"] = ind
            fred_frames.append(dff[(dff["DATE"] >= "2023-10-01") & (dff["DATE"] <= DATE_TILL)])
        df_fred_raw = pd.concat(fred_frames, ignore_index=True)

        if not os.path.exists(os.path.join(RAW_DIR, "news_moex.parquet")) or REFRESH_RAW:
            mn_rows, mn_cols, start, stop_l = [], None, 0, False
            while not stop_l:
                bl = get_json_retry("https://iss.moex.com/iss/sitenews.json", {"start": start, "iss.meta": "off"})["sitenews"]
                if mn_cols is None: mn_cols = bl["columns"]
                rows = bl["data"]
                if not rows: break
                p_idx = mn_cols.index("published_at")
                for row in rows:
                    pdt = str(row[p_idx])[:10]
                    if pdt < DATE_FROM: stop_l = True; break
                    if pdt <= DATE_TILL: mn_rows.append(row)
                start += len(rows)
            df_news_moex_raw = pd.DataFrame(mn_rows, columns=mn_cols)
            df_news_moex_raw["source"] = "MOEX"
        else:
            df_news_moex_raw = pd.read_parquet(os.path.join(RAW_DIR, "news_moex.parquet"))

        for fn, fr in [
            ("cbr_fx.parquet", df_cbr_fx_raw), ("cbr_keyrate.parquet", df_cbr_kr_raw), ("cbr_metals.parquet", df_cbr_met_raw),
            ("moex_metals.parquet", df_moex_met_raw), ("moex_rgbi.parquet", df_rgbi_raw), ("moex_rusfar.parquet", df_rusfar_raw),
            ("moex_rugold.parquet", df_rugold_raw), ("moex_forts_br.parquet", df_forts_br_raw), ("moex_forts_ng.parquet", df_forts_ng_raw),
            ("fred_commodities.parquet", df_fred_raw), ("news_moex.parquet", df_news_moex_raw),
        ]:
            save_raw_parquet(fr, fn)
        macro_mode = "API (CBR+MOEX+FRED)"

    if include_oil:
        df_urals_raw, oil_status = fetch_urals(root, DATE_FROM, DATE_TILL, refresh=REFRESH_RAW, session=session)
    else:
        oil_file = root / "data/raw/urals_oilprice.parquet"
        df_urals_raw = pd.read_parquet(oil_file) if oil_file.exists() else None
        status_file = root / "data/raw/urals_status.json"
        oil_status = json.loads(status_file.read_text()) if status_file.exists() else {"status": "not_requested"}

    timings["Загрузка сырых данных (API/кэш)"] = round(time.perf_counter() - t0, 3)
    print(f"Акции: {stocks_mode} | Макро/Сырье: {macro_mode} ({timings['Загрузка сырых данных (API/кэш)']} с)")
    print(f"1D: {df_moex_daily_raw.shape} | 60m: {df_moex_hourly_raw.shape} | Канонических бумаг: {df_moex_daily_raw['CANONICAL_SECID'].nunique()} | Urals API: {'да' if df_urals_raw is not None else 'пропуск (нет OILPRICE_API_TOKEN)'}")

    return {k: v for k, v in locals().items() if k.endswith("_raw")}, timings, oil_status
