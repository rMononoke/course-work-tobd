"""Макрофакторы: отдельные прогнозная и описательная таблицы."""
import time
import numpy as np
import pandas as pd
from .config import DATE_FROM, DATE_TILL
from .prepare import build_front_month, index_table


def prepare_macro(raw, start=DATE_FROM, end=DATE_TILL):
    DATE_FROM, DATE_TILL = start, end
    df_cbr_fx_raw = raw.get("df_cbr_fx_raw")
    df_cbr_kr_raw = raw.get("df_cbr_kr_raw")
    df_cbr_met_raw = raw.get("df_cbr_met_raw")
    df_moex_met_raw = raw.get("df_moex_met_raw")
    df_rgbi_raw = raw.get("df_rgbi_raw")
    df_rusfar_raw = raw.get("df_rusfar_raw")
    df_rugold_raw = raw.get("df_rugold_raw")
    df_forts_br_raw = raw.get("df_forts_br_raw")
    df_forts_ng_raw = raw.get("df_forts_ng_raw")
    df_fred_raw = raw.get("df_fred_raw")
    df_urals_raw = raw.get("df_urals_raw")
    t0 = time.perf_counter()

    # 2.1. ЦБ FX + KeyRate + Драгметаллы
    df_fx = df_cbr_fx_raw.copy()
    df_fx["TRADEDATE"] = pd.to_datetime(df_fx["Date"], format="%d.%m.%Y")
    df_fx["VunitRate_num"] = pd.to_numeric(df_fx["VunitRate"].str.replace(",", ".", regex=False), errors="coerce")
    df_fx_wide = df_fx.pivot_table(index="TRADEDATE", columns="CharCode", values="VunitRate_num", aggfunc="last").rename(columns={"USD": "USD_RUB", "EUR": "EUR_RUB", "CNY": "CNY_RUB"}).reset_index()

    df_kr = df_cbr_kr_raw.copy()
    df_kr["TRADEDATE"] = pd.to_datetime(df_kr["DT"].str.slice(0, 10))
    df_kr["KEY_RATE_PCT"] = pd.to_numeric(df_kr["KeyRate"].str.replace(",", ".", regex=False), errors="coerce")
    df_kr = df_kr[["TRADEDATE", "KEY_RATE_PCT"]].drop_duplicates("TRADEDATE")

    df_cmet = df_cbr_met_raw.copy()
    df_cmet["TRADEDATE"] = pd.to_datetime(df_cmet["Date"], format="%d.%m.%Y")
    df_cmet["SELL_NUM"] = pd.to_numeric(df_cmet["Sell"].str.replace(",", ".", regex=False), errors="coerce")
    cmet_map = {"1": "CBR_GOLD_RUB", "2": "CBR_SILVER_RUB", "3": "CBR_PLATINUM_RUB", "4": "CBR_PALLADIUM_RUB"}
    df_cmet["COL"] = df_cmet["Code"].map(cmet_map)
    df_cmet_wide = df_cmet.pivot_table(index="TRADEDATE", columns="COL", values="SELL_NUM", aggfunc="last").reset_index()

    # 2.2. MOEX CETS (GLDRUB_TOM, SLVRUB_TOM) + RUGOLD + RGBI + RUSFAR
    df_mmet = df_moex_met_raw.copy()
    df_mmet["TRADEDATE"] = pd.to_datetime(df_mmet["TRADEDATE"])
    df_mmet["CLOSE"] = pd.to_numeric(df_mmet["CLOSE"], errors="coerce")
    df_mmet = df_mmet[df_mmet["CLOSE"] > 0]
    df_mmet_wide = df_mmet[df_mmet["SECID"].isin(["GLDRUB_TOM", "SLVRUB_TOM"])].pivot_table(index="TRADEDATE", columns="SECID", values="CLOSE", aggfunc="last").rename(columns={"GLDRUB_TOM": "MOEX_GLDRUB_CLOSE", "SLVRUB_TOM": "MOEX_SLVRUB_CLOSE"}).reset_index()

    df_rgbi = df_rgbi_raw[["TRADEDATE", "CLOSE"]].rename(columns={"CLOSE": "RGBI_CLOSE"}).copy()
    df_rgbi["TRADEDATE"] = pd.to_datetime(df_rgbi["TRADEDATE"])
    df_rgbi["RGBI_CLOSE"] = pd.to_numeric(df_rgbi["RGBI_CLOSE"], errors="coerce")
    df_rgbi = df_rgbi.dropna().drop_duplicates("TRADEDATE").sort_values("TRADEDATE")
    df_rgbi["RGBI_RET_1D"] = np.log(df_rgbi["RGBI_CLOSE"] / df_rgbi["RGBI_CLOSE"].shift(1))

    df_rusfar = df_rusfar_raw[["TRADEDATE", "CLOSE"]].rename(columns={"CLOSE": "RUSFAR_PCT"}).copy()
    df_rusfar["TRADEDATE"] = pd.to_datetime(df_rusfar["TRADEDATE"])
    df_rusfar["RUSFAR_PCT"] = pd.to_numeric(df_rusfar["RUSFAR_PCT"], errors="coerce")
    df_rusfar = df_rusfar.dropna().drop_duplicates("TRADEDATE")

    df_rgd = df_rugold_raw[["TRADEDATE", "CLOSE"]].rename(columns={"CLOSE": "RUGOLD_CLOSE"}).copy()
    df_rgd["TRADEDATE"] = pd.to_datetime(df_rgd["TRADEDATE"])
    df_rgd["RUGOLD_CLOSE"] = pd.to_numeric(df_rgd["RUGOLD_CLOSE"], errors="coerce")
    df_rgd = df_rgd.dropna().drop_duplicates("TRADEDATE").sort_values("TRADEDATE")
    df_rgd["RUGOLD_RET_1D"] = np.log(df_rgd["RUGOLD_CLOSE"] / df_rgd["RUGOLD_CLOSE"].shift(1))

    # 2.3. Склейка front-month FORTS Brent (BR) и NatGas (NG) по максимальному торговому объему дня
    df_br_fut = build_front_month(df_forts_br_raw, "BR")
    df_ng_fut = build_front_month(df_forts_ng_raw, "NG")

    # 2.4. FRED сырьё: ежедневный Brent + помесячные цветмет и руда со сдвигом +32 дня (без утечки)
    df_fr = df_fred_raw.copy()
    df_fr["VALUE_NUM"] = pd.to_numeric(df_fr["VALUE"], errors="coerce")
    df_fr["DATE"] = pd.to_datetime(df_fr["DATE"])
    df_fr = df_fr.dropna(subset=["VALUE_NUM"])

    df_fr_brent = df_fr[df_fr["INDICATOR"] == "BRENT_FRED_USD"][["DATE", "VALUE_NUM"]].rename(columns={"DATE": "TRADEDATE", "VALUE_NUM": "BRENT_FRED_USD"})
    df_fr_metals = df_fr[df_fr["INDICATOR"] != "BRENT_FRED_USD"].copy()
    df_fr_metals["TRADEDATE"] = df_fr_metals["DATE"] + pd.Timedelta(days=32)  # ONLY EDA: assumed lag, not a publication guarantee
    df_fr_metals_wide = df_fr_metals.pivot_table(index="TRADEDATE", columns="INDICATOR", values="VALUE_NUM", aggfunc="last").reset_index()

    # Объединение на непрерывном календарном ряду
    cal_macro = pd.DataFrame({"TRADEDATE": pd.date_range(pd.Timestamp(DATE_FROM) - pd.Timedelta(days=40), pd.Timestamp(DATE_TILL), freq="D")})
    df_macro_clean = cal_macro
    for tbl in [df_kr, df_fx_wide, df_cmet_wide, df_mmet_wide, df_rgbi, df_rusfar, df_rgd, df_br_fut, df_ng_fut, df_fr_brent, df_fr_metals_wide]:
        df_macro_clean = df_macro_clean.merge(tbl, on="TRADEDATE", how="left")

    df_macro_clean = df_macro_clean.sort_values("TRADEDATE")
    ff_cols = [c for c in df_macro_clean.columns if c != "TRADEDATE" and not c.endswith("_RET_1D") and not c.endswith("_ROLL")]
    df_macro_clean[ff_cols] = df_macro_clean[ff_cols].ffill()
    ret_cols_m = [c for c in df_macro_clean.columns if c.endswith("_RET_1D")]
    roll_cols = [c for c in df_macro_clean if c.endswith("_ROLL")]
    df_macro_clean[roll_cols] = df_macro_clean[roll_cols].fillna(0).astype(int)
    df_macro_clean["BRENT_RUB"] = df_macro_clean["BR_FUT_SETTLE"] * df_macro_clean["USD_RUB"]

    if df_urals_raw is not None:
        df_u = df_urals_raw[["TRADEDATE", "URALS_USD"]].copy()
        df_u["TRADEDATE"] = pd.to_datetime(df_u["TRADEDATE"], utc=True).dt.tz_localize(None).dt.normalize()
        df_macro_clean = df_macro_clean.merge(df_u, on="TRADEDATE", how="left", validate="one_to_one")
        # No filling across unknown publication dates for Urals.
        df_macro_clean["BRENT_URALS_SPREAD"] = df_macro_clean.BR_FUT_SETTLE - df_macro_clean.URALS_USD

    df_macro_clean = df_macro_clean[df_macro_clean["TRADEDATE"] >= pd.Timestamp(DATE_FROM)].reset_index(drop=True)

    # CBR/MOEX values are admitted only from previous calendar dates; all revised
    # FRED/OilPrice history remains in the descriptive context table.
    excluded = [c for c in df_macro_clean if "FRED" in c or "URALS" in c]
    base = df_macro_clean.drop(columns=excluded).copy()
    base["MACRO_SOURCE_DATE"] = base.TRADEDATE
    base["TRADEDATE"] = base.TRADEDATE + pd.Timedelta(days=1)
    base = base.rename(columns={c: c + "_LAG1D" for c in base if c not in ["TRADEDATE", "MACRO_SOURCE_DATE"]})
    for key, name in [("df_imoex_raw", "IMOEX_CLOSE"), ("df_rvi_raw", "RVI_CLOSE")]:
        t = index_table(raw[key], name)
        t[name.replace("CLOSE", "RET_1D")] = np.log(t[name] / t[name].shift())
        base = base.merge(t, on="TRADEDATE", how="outer", validate="one_to_one")
    base = base[base.TRADEDATE.between(pd.Timestamp(DATE_FROM), pd.Timestamp(DATE_TILL))]
    assert (base.MACRO_SOURCE_DATE.dropna() < base.loc[base.MACRO_SOURCE_DATE.notna(), "TRADEDATE"]).all()
    return base.sort_values("TRADEDATE").reset_index(drop=True), df_macro_clean.reset_index(drop=True)
