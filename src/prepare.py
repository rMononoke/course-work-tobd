"""Каузальная подготовка котировок и временное совмещение источников.

Прогноз формируется после 23:59:59 Europe/Moscow даты t, исполнение —
не ранее открытия следующей торговой сессии. RFSD/FRED/Urals — только EDA.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from .config import SECTOR_NAMES

SPLIT_EVENTS = [
    ("TRNFP", "2024-02-21", .01), ("GMKN", "2024-04-08", .01),
    ("VTBR", "2024-07-15", 5000.), ("PLZL", "2025-03-27", .1),
    ("T", "2026-04-17", .1),
]
KEY = ["SECID", "TRADEDATE"]


def assert_ohlc(df, cols=("OPEN", "HIGH", "LOW", "CLOSE")):
    o, h, l, c = cols
    x = df[list(cols)]
    if not np.isfinite(x.to_numpy(dtype=float)).all() or (x <= 0).any().any():
        raise ValueError("Missing/nonpositive OHLC")
    if (df[h] < df[[o, c, l]].max(axis=1)).any() or (df[l] > df[[o, c, h]].min(axis=1)).any():
        raise ValueError("OHLC bounds violated")


def unique_or_equal(df, keys, values):
    """Разрешать только содержательно одинаковые дубли, а не случайный keep=last."""
    duplicate = df[df.duplicated(keys, keep=False)]
    if not duplicate.empty and duplicate.groupby(keys)[values].nunique(dropna=False).gt(1).any().any():
        raise ValueError(f"Conflicting duplicates: {keys}")
    return df.drop_duplicates(keys, keep="last").copy()


def ffd_weights(d=.4, threshold=1e-4, max_length=60):
    weights = [1.]
    for k in range(1, max_length):
        value = -weights[-1] * (d - k + 1) / k
        if abs(value) < threshold:
            break
        weights.append(value)
    return np.array(weights[::-1])


def ffd_series(s):
    w = ffd_weights()
    # Normalize to the segment's first close. Retrospective changes of share units
    # then cancel, including the non-zero sum of truncated fractional weights.
    return pd.Series(np.log(s / s.iloc[0]).rolling(len(w), min_periods=len(w)).apply(
        lambda a: np.dot(w, a), raw=True), index=s.index)


def index_table(raw, name):
    out = raw[["TRADEDATE", "CLOSE"]].rename(columns={"CLOSE": name}).copy()
    out.TRADEDATE = pd.to_datetime(out.TRADEDATE).dt.normalize()
    out[name] = pd.to_numeric(out[name], errors="coerce")
    out = unique_or_equal(out.dropna(), ["TRADEDATE"], [name]).sort_values("TRADEDATE")
    if (out[name] <= 0).any():
        raise ValueError(f"Invalid index {name}")
    return out.reset_index(drop=True)


def prepare_quotes(raw: dict):
    d = raw["df_moex_daily_raw"].copy()
    d = d.rename(columns={"SECID": "ORIGINAL_SECID", "CANONICAL_SECID": "SECID"})
    d.TRADEDATE = pd.to_datetime(d.TRADEDATE).dt.normalize()
    if set(d.TRADINGSESSION.unique()) != {3}:
        raise ValueError("Daily history must contain trading-day totals (session=3)")
    numeric = ["OPEN", "HIGH", "LOW", "CLOSE", "WAPRICE", "VOLUME", "VALUE", "NUMTRADES"]
    for col in numeric:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    removed = d[d[["OPEN", "HIGH", "LOW", "CLOSE"]].isna().any(axis=1)].copy()
    if not removed.empty and removed.VOLUME.fillna(0).ne(0).any():
        raise ValueError("Incomplete daily OHLC with positive volume requires review")
    d = d.dropna(subset=["OPEN", "HIGH", "LOW", "CLOSE"])
    d = unique_or_equal(d, KEY, numeric).sort_values(KEY).reset_index(drop=True)
    assert_ohlc(d)
    d["DAILY_PRICE_FACTOR"] = 1.
    for ticker, date, multiplier in SPLIT_EVENTS:
        mask = d.SECID.eq(ticker) & d.TRADEDATE.lt(pd.Timestamp(date))
        d.loc[mask, "DAILY_PRICE_FACTOR"] *= multiplier
    for col in ["OPEN", "HIGH", "LOW", "CLOSE", "WAPRICE"]:
        d[col] *= d.DAILY_PRICE_FACTOR
    # Candle prices may be adjusted while historical quantities remain raw.
    d["VOLUME"] = (d.VOLUME / d.DAILY_PRICE_FACTOR).round().astype("int64")
    keep = ["ORIGINAL_SECID", "SECID", "SECTOR_CODE", "SECTOR_NAME", "BOARDID", "SHORTNAME",
            "TRADEDATE", *numeric, "CURRENCYID", "DAILY_PRICE_FACTOR"]
    d = d[keep].copy()
    # Current listing metadata is descriptive; it is not allowed in model features.
    ref = raw["df_moex_sec_raw"][["SECID", "ISIN", "LISTLEVEL", "LOTSIZE"]].drop_duplicates("SECID")
    d = d.merge(ref, on="SECID", how="left", validate="many_to_one")
    d["IS_REDOMICILIATION_CHAIN"] = d.ORIGINAL_SECID.ne(d.SECID).astype(int)
    s = raw["df_sector_idx_raw"][["SECID", "TRADEDATE", "CLOSE"]].rename(
        columns={"SECID": "SECTOR_CODE", "CLOSE": "SECTOR_INDEX_CLOSE"}).copy()
    s.TRADEDATE = pd.to_datetime(s.TRADEDATE)
    s.SECTOR_INDEX_CLOSE = pd.to_numeric(s.SECTOR_INDEX_CLOSE, errors="coerce")
    s = unique_or_equal(s.dropna(), ["SECTOR_CODE", "TRADEDATE"], ["SECTOR_INDEX_CLOSE"])
    s = s.sort_values(["SECTOR_CODE", "TRADEDATE"])
    s["SECTOR_INDEX_RET_1D"] = np.log(s.SECTOR_INDEX_CLOSE / s.groupby("SECTOR_CODE").SECTOR_INDEX_CLOSE.shift())
    calendar = pd.DatetimeIndex(sorted(s.TRADEDATE.unique()))
    rank = pd.Series(np.arange(len(calendar)), index=calendar)
    d["PREV_TRADEDATE"] = d.groupby("SECID").TRADEDATE.shift()
    d["GAP_CAL_DAYS"] = (d.TRADEDATE - d.PREV_TRADEDATE).dt.days
    missing = d.TRADEDATE.map(rank) - d.PREV_TRADEDATE.map(rank) - 1
    d["MISSING_MARKET_SESSIONS"] = missing.fillna(0).astype(int)
    if d.MISSING_MARKET_SESSIONS.lt(0).any() or d.TRADEDATE.map(rank).isna().any():
        raise ValueError("Stock dates disagree with exchange calendar")
    d["IS_POST_HALT_BAR"] = d.MISSING_MARKET_SESSIONS.gt(0).astype(int)
    d["SEGMENT_ID"] = d.groupby("SECID").IS_POST_HALT_BAR.cumsum()
    d["CONTIGUOUS_BARS"] = d.groupby(["SECID", "SEGMENT_ID"]).cumcount() + 1
    prev = d.groupby("SECID").CLOSE.shift()
    d["LOG_RETURN_1D"] = np.log(d.CLOSE / prev)
    d["OPEN_GAP_PCT"] = d.OPEN / prev - 1
    d["IS_GAP_DOWN_SHOCK"] = ((d.OPEN_GAP_PCT <= -.04) & (d.LOG_RETURN_1D <= -.04)).astype(int)
    # This is NOT a dividend label. No unverified dividend dates are invented.
    d["DIVIDEND_STATUS"] = "not_verified"
    d["INTRADAY_RANGE_1D"] = (d.HIGH - d.LOW) / d.CLOSE
    d["LOG_VALUE"] = np.log1p(d.VALUE)
    hl, co = np.log(d.HIGH / d.LOW), np.log(d.CLOSE / d.OPEN)
    d["PARKINSON_VOL_1D"] = np.sqrt(hl ** 2 / (4 * np.log(2)))
    d["GARMAN_KLASS_VOL_1D"] = np.sqrt((.5 * hl ** 2 - (2 * np.log(2) - 1) * co ** 2).clip(lower=0))
    d["LOG_CLOSE_FFD"] = d.groupby(["SECID", "SEGMENT_ID"]).CLOSE.transform(ffd_series)
    d = d.merge(s, on=["SECTOR_CODE", "TRADEDATE"], how="left", validate="many_to_one")
    prior = s[["SECTOR_CODE", "TRADEDATE", "SECTOR_INDEX_CLOSE"]].rename(
        columns={"TRADEDATE": "PREV_TRADEDATE", "SECTOR_INDEX_CLOSE": "PREV_SECTOR_CLOSE"})
    d = d.merge(prior, on=["SECTOR_CODE", "PREV_TRADEDATE"], how="left", validate="many_to_one")
    d["EXCESS_RET_VS_SECTOR"] = d.LOG_RETURN_1D - np.log(d.SECTOR_INDEX_CLOSE / d.PREV_SECTOR_CLOSE)
    d = d.drop(columns="PREV_SECTOR_CLOSE")
    hourly, reconciliation, duplicate_audit = normalize_hourly(raw["df_moex_hourly_raw"], d, calendar)
    first = hourly.groupby(KEY).begin.transform("min")
    hourly["HOUR"] = hourly.begin.dt.hour
    hourly["HOURLY_RET"] = hourly.close / hourly.open - 1
    hourly["HOURLY_HL_PCT"] = (hourly.high - hourly.low) / hourly.close
    hourly["FIRST_BAR_VALUE"] = hourly.value.where(hourly.begin.eq(first), 0)
    hourly["EVENING_VALUE"] = hourly.value.where(hourly.HOUR >= 19, 0)
    agg = hourly.groupby(KEY, as_index=False).agg(
        HOURS_COUNT=("close", "size"), INTRADAY_RET_STD=("HOURLY_RET", "std"),
        INTRADAY_HOURLY_HL_MEAN=("HOURLY_HL_PCT", "mean"),
        HOURLY_VALUE=("value", "sum"), FIRST_BAR_VALUE=("FIRST_BAR_VALUE", "sum"),
        EVENING_VALUE=("EVENING_VALUE", "sum"))
    agg["INTRADAY_RET_STD"] = agg.INTRADAY_RET_STD.fillna(0.)
    agg["FIRST_TRADED_HOUR_VALUE_SHARE"] = agg.FIRST_BAR_VALUE / agg.HOURLY_VALUE
    agg["EVENING_VOL_SHARE"] = agg.EVENING_VALUE / agg.HOURLY_VALUE
    agg = agg.drop(columns=["FIRST_BAR_VALUE", "EVENING_VALUE"])
    d = d.sort_values(KEY).reset_index(drop=True)
    return {"daily": d, "hourly": hourly, "hourly_agg": agg, "sector_indices": s,
            "calendar": calendar, "removed_daily": removed,
            "reconciliation": reconciliation, "hourly_duplicates": duplicate_audit}


def normalize_hourly(raw, daily, calendar):
    """Select only documented split scales, then reconcile whole-day OHLC.

    No arbitrary fitted price multipliers are allowed. The scale audit is
    retrospective data normalization, not an intraday predictive feature.
    """
    h = raw.rename(columns={"SECID": "ORIGINAL_SECID", "CANONICAL_SECID": "SECID"}).copy()
    h.begin, h.end = pd.to_datetime(h.begin), pd.to_datetime(h.end)
    h["CALENDAR_DATE"] = h.begin.dt.normalize()
    positions = calendar.searchsorted(h.CALENDAR_DATE, side="left")
    if (positions >= len(calendar)).any():
        raise ValueError("Hourly bars after last known trading-session date")
    # Weekend additional sessions belong to the next exchange trading day.
    # Keep the actual begin/end timestamps; do not pretend weekend bars traded Monday.
    h["TRADEDATE"] = calendar.take(positions)
    for col in ["open", "high", "low", "close", "value", "volume"]:
        h[col] = pd.to_numeric(h[col], errors="raise")
    assert_ohlc(h, ("open", "high", "low", "close"))
    if (h[["volume", "value"]] < 0).any().any():
        raise ValueError("Negative hourly volume/turnover")
    # Decide price scale separately for each alias/day, before duplicate removal.
    alias_keys = ["SECID", "ORIGINAL_SECID", "TRADEDATE"]
    last = h.sort_values("begin").groupby(alias_keys, as_index=False).agg(RAW_H_CLOSE=("close", "last"))
    last = last.merge(daily[KEY + ["CLOSE", "DAILY_PRICE_FACTOR"]], on=KEY,
                      how="left", validate="many_to_one")
    if last.CLOSE.isna().any():
        raise ValueError("Hourly bars without daily stock observation")
    ratio = last.CLOSE / last.RAW_H_CLOSE
    candidates = np.array([1., .01, 100., .1, 10., 5000., 1 / 5000.])
    errors = abs(np.log(ratio.to_numpy()[:, None] / candidates))
    last["HOURLY_PRICE_FACTOR"] = candidates[errors.argmin(axis=1)]
    if (errors.min(axis=1) > np.log(1.02)).any():
        raise ValueError("Unexplained hourly/daily scale discrepancy >2%; inspect raw sources")
    # For unaffected issuers accept only factor=1; scale jumps need corporate evidence.
    affected = {x[0] for x in SPLIT_EVENTS}
    if (last.loc[~last.SECID.isin(affected), "HOURLY_PRICE_FACTOR"] != 1).any():
        raise ValueError("Unregistered corporate price adjustment")
    h = h.merge(last[alias_keys + ["HOURLY_PRICE_FACTOR", "DAILY_PRICE_FACTOR"]],
                on=alias_keys, validate="many_to_one")
    for col in ["open", "high", "low", "close"]:
        h[col] *= h.HOURLY_PRICE_FACTOR
    # Cached candle quantities are in historical share units (checked against history).
    h["volume"] = (h.volume / h.DAILY_PRICE_FACTOR).round().astype("int64")
    duplicate_audit = h[h.duplicated(["SECID", "begin"], keep=False)].copy()
    # Floating-point multiplication of legacy aliases may differ by roundoff.
    for _, group in duplicate_audit.groupby(["SECID", "begin"]):
        if not np.allclose(group[["open", "high", "low", "close", "volume", "value"]],
                           group[["open", "high", "low", "close", "volume", "value"]].iloc[0],
                           rtol=1e-10, atol=1e-8):
            raise ValueError("Conflicting hourly aliases after normalization")
    h = h.sort_values(["SECID", "begin", "ORIGINAL_SECID"]).drop_duplicates(["SECID", "begin"])
    h = h.sort_values(["SECID", "begin"]).reset_index(drop=True)
    assert_ohlc(h, ("open", "high", "low", "close"))
    rec = h.groupby(KEY, as_index=False).agg(
        H_OPEN=("open", "first"), H_HIGH=("high", "max"), H_LOW=("low", "min"),
        H_CLOSE=("close", "last"), H_VOLUME=("volume", "sum"), H_VALUE=("value", "sum"))
    rec = daily[KEY + ["OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "VALUE"]].merge(
        rec, on=KEY, how="left", validate="one_to_one")
    for col in ["OPEN", "HIGH", "LOW", "CLOSE"]:
        rec[f"{col}_REL_ERROR"] = abs(rec[f"H_{col}"] / rec[col] - 1)
    rec["VOLUME_REL_ERROR"] = abs(rec.H_VOLUME / rec.VOLUME - 1)
    rec["VALUE_REL_ERROR"] = abs(rec.H_VALUE / rec.VALUE - 1)
    if rec.H_CLOSE.isna().any() or rec.CLOSE_REL_ERROR.gt(1e-6).any():
        raise ValueError("Daily/hourly close reconciliation failed")
    # Turnover differences are retained as source/session quality flags, never hidden.
    rec["IS_HOURLY_COMPLETE"] = (rec[["OPEN_REL_ERROR", "HIGH_REL_ERROR", "LOW_REL_ERROR",
                                                      "VALUE_REL_ERROR", "VOLUME_REL_ERROR"]].max(axis=1) <= .01).astype(int)
    return h, rec, duplicate_audit


def build_front_month(raw, prefix):
    d = raw[["TRADEDATE", "SECID", "SETTLEPRICE", "VOLUME", "OPENPOSITION"]].copy()
    d.TRADEDATE = pd.to_datetime(d.TRADEDATE)
    for col in ["SETTLEPRICE", "VOLUME", "OPENPOSITION"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = unique_or_equal(d.dropna(subset=["SETTLEPRICE"]), ["SECID", "TRADEDATE"],
                        ["SETTLEPRICE", "VOLUME", "OPENPOSITION"])
    history = d.set_index(["SECID", "TRADEDATE"]).SETTLEPRICE
    d = d.sort_values(["TRADEDATE", "VOLUME", "OPENPOSITION", "SECID"],
                      ascending=[True, False, False, True]).drop_duplicates("TRADEDATE").sort_values("TRADEDATE")
    prior_date = d.TRADEDATE.shift()
    prior_same = pd.MultiIndex.from_arrays([d.SECID, prior_date])
    previous = history.reindex(prior_same).to_numpy()
    d[f"{prefix}_FUT_RET_1D"] = np.log(d.SETTLEPRICE / previous)
    d[f"{prefix}_FUT_ROLL"] = (d.SECID.ne(d.SECID.shift()) & prior_date.notna()).astype(int)
    return d[["TRADEDATE", "SECID", "SETTLEPRICE", "OPENPOSITION",
              f"{prefix}_FUT_RET_1D", f"{prefix}_FUT_ROLL"]].rename(columns={
                  "SECID": f"{prefix}_CONTRACT", "SETTLEPRICE": f"{prefix}_FUT_SETTLE",
                  "OPENPOSITION": f"{prefix}_FUT_OI"}).reset_index(drop=True)


def factor_correlations(sectors, macro):
    m = macro.set_index("TRADEDATE").sort_index()
    f = pd.DataFrame({"BRENT_RET": m.BR_FUT_RET_1D,
                      "BRENT_RUB_RET": m.BR_FUT_RET_1D + np.log(m.USD_RUB / m.USD_RUB.shift()),
                      "GOLD_RET": m.RUGOLD_RET_1D,
                      "USD_RET": np.log(m.USD_RUB / m.USD_RUB.shift()),
                      "RGBI_RET": m.RGBI_RET_1D})
    s = sectors.pivot(index="TRADEDATE", columns="SECTOR_CODE", values="SECTOR_INDEX_RET_1D")
    corr, counts = pd.DataFrame(index=SECTOR_NAMES, columns=f.columns, dtype=float), pd.DataFrame(index=SECTOR_NAMES, columns=f.columns, dtype=int)
    for sector in corr.index:
        for factor in corr.columns:
            pairs = pd.concat([s[sector], f[factor]], axis=1).dropna()
            if len(pairs) < 100:
                raise ValueError(f"Insufficient correlation pairs: {sector}, {factor}")
            corr.loc[sector, factor] = pairs.iloc[:, 0].corr(pairs.iloc[:, 1])
            counts.loc[sector, factor] = len(pairs)
    if corr.isna().any().any():
        raise ValueError("Undefined correlations")
    return corr, counts


def dense_news(agg, calendar, groups=None):
    keys = ["TRADEDATE"] if groups is None else [groups[0], "TRADEDATE"]
    index = calendar if groups is None else pd.MultiIndex.from_product([groups[1], calendar], names=keys)
    out = agg.set_index(keys).reindex(index).fillna(0.).rename_axis(keys).reset_index()
    numeric = [c for c in out.columns if c not in keys]
    for col in numeric:
        out[col + "_LAG1"] = out[col].shift() if groups is None else out.groupby(groups[0])[col].shift()
        out[col + "_LAG1"] = out[col + "_LAG1"].fillna(0.)
    out["NEWS_PREV_MARKET_DATE"] = out.TRADEDATE.map(pd.Series(calendar, index=calendar).shift())
    return out


def merge_daily(quotes, macro, news):
    d = quotes["daily"].merge(quotes["hourly_agg"], on=KEY, how="left", validate="one_to_one")
    d = d.merge(quotes["reconciliation"][KEY + ["IS_HOURLY_COMPLETE"]], on=KEY, validate="one_to_one")
    for table in [macro, news["market"], news["sector"], news["ticker"]]:
        keys = KEY if "SECID" in table else ["SECTOR_CODE", "TRADEDATE"] if "SECTOR_CODE" in table else ["TRADEDATE"]
        if "NEWS_PREV_MARKET_DATE" in d and "NEWS_PREV_MARKET_DATE" in table:
            table = table.drop(columns="NEWS_PREV_MARKET_DATE")
        d = d.merge(table, on=keys, how="left", validate="many_to_one")
    d["DECISION_AT"] = d.TRADEDATE.dt.tz_localize("Europe/Moscow") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    d["ML_ELIGIBLE"] = (d.CONTIGUOUS_BARS.ge(len(ffd_weights())) & d.IS_POST_HALT_BAR.eq(0)
                         & d.IS_HOURLY_COMPLETE.eq(1)).astype(int)
    # Descriptive/revised RFSD, FRED and Urals are stored separately, never auto-joined.
    if any(c.startswith("RFSD_") or "FRED" in c or "URALS" in c for c in d.columns):
        raise ValueError("Non point-in-time sources leaked into master daily")
    return d.sort_values(KEY).reset_index(drop=True)
