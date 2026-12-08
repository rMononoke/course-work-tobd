"""OilPriceAPI: история Urals, пагинация и безопасный статус доступа."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests


def load_project_env(root: Path) -> None:
    """Загрузить только ожидаемые переменные; значения никогда не печатать."""
    path = root / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key in {"OILPRICE_API_TOKEN", "FRED_API_KEY"}:
                os.environ.setdefault(key, value.strip().strip("\"'"))


def fetch_urals(root: Path, start: str, end: str, *, refresh: bool = False,
                session: requests.Session | None = None) -> tuple[pd.DataFrame | None, dict]:
    load_project_env(root)
    cache = root / "data/raw/urals_oilprice.parquet"
    status_path = root / "data/raw/urals_status.json"
    if not refresh and cache.exists() and status_path.exists():
        status = json.loads(status_path.read_text())
        if status.get("requested_from") == start and status.get("requested_till") == end:
            return pd.read_parquet(cache), {**status, "mode": "cache"}
    status = {"source": "OilPriceAPI", "endpoint": "/v1/prices/historical",
              "requested_from": start, "requested_till": end,
              "checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "ml_allowed": False, "reason": "Historical publication vintages not established"}
    token = os.environ.get("OILPRICE_API_TOKEN", "")
    if not token:
        status.update(status="not_configured", rows=0)
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2))
        return None, status
    client = session or requests.Session()
    rows, page = [], 1
    seen_pages = set()
    while True:
        response = client.get("https://api.oilpriceapi.com/v1/prices/historical",
                              headers={"Authorization": f"Token {token}"},
                              params={"by_code": "URALS_CRUDE_USD", "start_date": start,
                                      "end_date": end, "interval": "daily", "page": page,
                                      "per_page": 500}, timeout=60)
        if response.status_code in {401, 402, 403, 404, 422}:
            status.update(status="unavailable", http_status=response.status_code, rows=0)
            # Не сохраняем тело ошибки: оно может содержать сведения об аккаунте.
            status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2))
            return None, status
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data", {})
        batch = data.get("prices", [])
        if not batch:
            break
        signature = tuple((p.get("created_at"), p.get("price")) for p in batch)
        if signature in seen_pages:
            raise ValueError("OilPriceAPI repeated a page; refusing truncated history")
        seen_pages.add(signature)
        rows.extend(batch)
        meta = data.get("pagination", payload.get("pagination", {}))
        last_page = meta.get("last_page", meta.get("total_pages"))
        if last_page is not None:
            if page >= int(last_page):
                break
        elif len(batch) < 500 and not meta.get("has_more", False):
            break
        page += 1
        if page > 100:
            raise ValueError("Unexpected OilPriceAPI pagination depth")
    frame = pd.DataFrame(rows)
    if frame.empty:
        status.update(status="empty", rows=0)
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2))
        return None, status
    frame["OBSERVED_AT_UTC"] = pd.to_datetime(frame["created_at"], utc=True)
    # daily buckets reference UTC dates; do not merge UTC-aware and naive timestamps.
    frame["TRADEDATE"] = frame["OBSERVED_AT_UTC"].dt.tz_localize(None).dt.normalize()
    frame["URALS_USD"] = pd.to_numeric(frame["price"], errors="coerce")
    frame = frame[frame.TRADEDATE.between(pd.Timestamp(start), pd.Timestamp(end))]
    frame = frame.dropna(subset=["URALS_USD"]).sort_values("OBSERVED_AT_UTC")
    frame = frame.drop_duplicates("TRADEDATE", keep="last").reset_index(drop=True)
    if frame.empty or (frame.URALS_USD <= 0).any():
        raise ValueError("Invalid OilPriceAPI history")
    frame.to_parquet(cache, index=False)
    status.update(status="downloaded", rows=len(frame), pages=page,
                  first_date=str(frame.TRADEDATE.min().date()),
                  last_date=str(frame.TRADEDATE.max().date()),
                  coverage_calendar_fraction=round(len(frame) / len(pd.date_range(start, end)), 4))
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2))
    return frame, status
