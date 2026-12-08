"""Аннотирование MOEX и лаги на общем торговом календаре."""
import html
import re
import numpy as np
import pandas as pd
from .config import TICKER_TO_SECTOR_CODE, SECTOR_NAMES
from .prepare import dense_news


def annotate_news(df_news_moex_raw, calendar):
    df_news_all = df_news_moex_raw[["id", "source", "tag", "title", "published_at"]].copy()
    df_news_all["published_dt"] = pd.to_datetime(df_news_all["published_at"], errors="coerce")
    if df_news_all.published_dt.isna().any():
        raise ValueError("Invalid news timestamps")
    df_news_all = df_news_all.drop_duplicates("id").copy()
    df_news_all["raw_text"] = df_news_all["title"].fillna("").apply(html.unescape).str.strip()
    df_news_all["text_low"] = df_news_all["raw_text"].str.lower()
    df_news_all["TEXT_CLEAN"] = df_news_all["text_low"].apply(lambda x: re.sub(r"\s+", " ", re.sub(r"[^а-яёa-z0-9\s\-]", " ", re.sub(r"https?://\S+", " ", x))).strip())

    # MOEX naive timestamps are Moscow local time. At end-of-day decision,
    # all messages of date t are observed; weekends map to the next actual session.
    df_news_all["PUBLISHED_AT_MSK"] = df_news_all.published_dt.dt.tz_localize("Europe/Moscow")
    publication_day = df_news_all.published_dt.dt.normalize()
    positions = calendar.searchsorted(publication_day, side="left")
    df_news_all["TRADEDATE"] = [calendar[i] if i < len(calendar) else pd.NaT for i in positions]

    def classify_event(t):
        if "ценового коридора" in t or "дестабилизации цен" in t:
            if "верхней границы" in t: return "corridor_up"
            if "нижней границы" in t: return "corridor_down"
            return "volatility_alert"
        if any(w in t for w in ("приостанов", "прекращ", "делистинг", "возобновлен")): return "trading_halt_resume"
        if any(w in t for w in ("уровень листинга", "включила акции", "исключила акции", "индекс")): return "index_listing"
        if any(w in t for w in ("прибыл", "убыт", "выручк", "мсфо", "рсбу", "дивиденд", "акци", "спрос", "распрод")): return "equity_corporate"
        if any(w in t for w in ("ключев", "цб рф", "банк россии", "ставк", "инфляц", "рубл", "валют", "нефт", "санкц")): return "macro_policy"
        if any(w in t for w in ("установлении риск-параметров", "изменении риск-параметров", "облигац", "репо", "аукцион", "спектра", "spectra", "полигон", "релиз")): return "routine_ops_debt"
        return "other"

    df_news_all["EVENT_TYPE"] = df_news_all["text_low"].apply(classify_event)

    # Словарь NER для 45 канонических эмитентов (включая старые коды редомициляции)
    TICKER_PATTERNS = {
        "LKOH": [r"\blkoh\b", r"лукойл"], "GAZP": [r"\bgazp\b", r"газпром(?!\s+нефт)"], "NVTK": [r"\bnvtk\b", r"новатэк"],
        "TATN": [r"\btatn\b", r"татнефт"], "ROSN": [r"\brosn\b", r"роснефт"], "SNGSP": [r"\bsngsp\b", r"сургутнефтегаз"],
        "TRNFP": [r"\btrnfp\b", r"транснефт"], "BANEP": [r"\bbanep\b", r"башнефт"], "SIBN": [r"\bsibn\b", r"газпром\s*нефт"],
        "T": [r"\(t\)", r"\btcsg\b", r"т-технолог", r"т-банк", r"тинькофф", r"\(ткс", r'мкпао\s*["«]?т["»]'],
        "VTBR": [r"\bvtbr\b", r"\bвтб\b"], "MOEX": [r"\bmoex\b", r"московск\w+\s+бирж\w*.*(?:финансов\w* результат|дивиденд|чист\w* прибыл|выручк)", r"(?:дивиденд|чист\w* прибыл|выручк).*московск\w+\s+бирж"],
        "SBER": [r"\bsber\b", r"(?<!иос_)сбербанк(?!\s+киб)"], "CBOM": [r"\bcbom\b", r"\bмкб\b", r"московск\w+\s+кредитн"],
        "SVCB": [r"\bsvcb\b", r"совкомбанк"], "DOMRF": [r"\bdomrf\b", r"дом\.рф"],
        "BSPB": [r"\bbspb\b", r"\bбсп\b", r"банк\s+санкт-петербург"], "RENI": [r"\breni\b", r"ренессанс"],
        "OZON": [r"\bozon\b", r"озон(?!\s*фарм)"], "HEAD": [r"\bhead\b", r"\bhhru\b", r"хэдхантер", r"headhunter"],
        "MTSS": [r"\bmtss\b", r"\bмтс\b"], "YDEX": [r"\bydex\b", r"\byndx\b", r"яндекс"],
        "RTKM": [r"\brtkm\b", r"ростелеком"], "POSI": [r"\bposi\b", r"групп\w+\s+позитив"],
        "CNRU": [r"\bcnru\b", r"\bcian\b", r"циан"], "VKCO": [r"\bvkco\b", r"\bмкпао\s*вк\b", r"вконтакте"],
        "ASTR": [r"\bastr\b", r"групп\w+\s+астра"],
        "X5": [r"\bx5\b", r"\bfive\b", r"икс\s*5", r"пятерочк"], "MDMG": [r"\bmdmg\b", r"мать\s+и\s+дитя"],
        "LENT": [r"\blent\b", r"лента\s+ао|ритейлер\w*\s+лента"], "MGNT": [r"\bmgnt\b", r"магнит(?!огор)"],
        "RAGR": [r"\bragr\b", r"русагро"], "OZPH": [r"\bozph\b", r"озон\s*фарм"],
        "FIXR": [r"\bfixr\b", r"\bfixp\b", r"фикс\s*прайс"], "PRMD": [r"\bprmd\b", r"промомед"], "APTK": [r"\baptk\b", r"аптек\w*\s*36"],
        "PLZL": [r"\bplzl\b", r"\bполюс(?!\s*б\d|\s*пбо)"], "GMKN": [r"\bgmkn\b", r"норникел", r"гмк"],
        "CHMF": [r"\bchmf\b", r"северстал"], "NLMK": [r"\bnlmk\b", r"нлмк"],
        "RUAL": [r"\brual\b", r"русал"], "MAGN": [r"\bmagn\b", r"\bммк\b", r"магнитогорск"],
        "ENPG": [r"\benpg\b", r"эн\+"], "ALRS": [r"\balrs\b", r"алрос"], "UGLD": [r"\bugld\b", r"\bюгк\b", r"южуралзолот"],
    }
    COMPILED_TICKERS = {t: re.compile("|".join(pats)) for t, pats in TICKER_PATTERNS.items()}
    EXACT_CODE_RE = {t: re.compile(rf"\b{t.lower()}\b") for t in TICKER_PATTERNS}
    BOND_NOISE_RE = re.compile(r"биржевых облигац|размещении облигац|иос_|ru000a")

    def extract_tickers_and_sectors(text):
        is_bond = bool(BOND_NOISE_RE.search(text))
        found_t = []
        for tkr, pat in COMPILED_TICKERS.items():
            if pat.search(text):
                if tkr != "MOEX" and is_bond and not EXACT_CODE_RE[tkr].search(text):
                    continue
                found_t.append(tkr)
        return found_t, sorted({TICKER_TO_SECTOR_CODE[t] for t in found_t})

    ner_res = df_news_all["text_low"].apply(extract_tickers_and_sectors)
    df_news_all["TICKERS_LIST"] = [x[0] for x in ner_res]
    df_news_all["SECTORS_LIST"] = [x[1] for x in ner_res]
    df_news_all["MENTIONED_TICKERS"] = [",".join(x) if x else "" for x in df_news_all["TICKERS_LIST"]]
    df_news_all["MENTIONED_SECTORS"] = [",".join(x) if x else "" for x in df_news_all["SECTORS_LIST"]]

    POS_BI_RE = [re.compile(p) for p in [r"прибыл\w*\s+вырос", r"прибыл\w*\s+увелич", r"убыт\w*\s+сниз", r"выручк\w*\s+вырос", r"ставк\w*\s+сниз", r"рекомендовал\w*\s+дивиденд", r"включил\w*\s+акц"]]
    NEG_BI_RE = [re.compile(p) for p in [r"убыт\w*\s+вырос", r"прибыл\w*\s+сниз", r"прибыл\w*\s+упал", r"выручк\w*\s+сниз", r"ставк\w*\s+повыс", r"отказ\w*\s+от\s+дивиденд", r"исключил\w*\s+акц"]]
    POS_UNI = ("дивиденд", "байбэк", "рекорд", "укреп", "одобрил", "поддержк", "опережающ")
    NEG_UNI = ("убыт", "санкц", "штраф", "дефолт", "обвал", "кризис", "делистинг", "огранич", "просадк", "дестабилизац", "паден")

    def evaluate_financial_sentiment(row):
        ev, txt = row["EVENT_TYPE"], row["text_low"]
        if ev == "routine_ops_debt": return 0.0, "neutral", 0
        if ev == "corridor_up": return 0.5, "positive", 1
        if ev == "corridor_down": return -0.5, "negative", 1
        if ev == "volatility_alert": return -0.6, "negative", 1
        if ev == "trading_halt_resume": return (0.3, "positive", 1) if "возобнов" in txt else (-0.7, "negative", 1)
        if ev == "index_listing":
            if any(w in txt for w in ("включ", "повыш", "начал")): return 0.5, "positive", 0
            if any(w in txt for w in ("исключ", "пониж")): return -0.5, "negative", 0
            return 0.0, "neutral", 0
        pos_pts = 2 * sum(1 for p in POS_BI_RE if p.search(txt))
        neg_pts = 2 * sum(1 for p in NEG_BI_RE if p.search(txt))
        txt_m = txt
        for p in POS_BI_RE + NEG_BI_RE: txt_m = p.sub(" ", txt_m)
        pos_pts += sum(1 for w in POS_UNI if w in txt_m)
        neg_pts += sum(1 for w in NEG_UNI if w in txt_m)
        score = float(np.clip((pos_pts - neg_pts) / max(pos_pts + neg_pts, 1), -1.0, 1.0))
        return score, ("positive" if score > 0 else ("negative" if score < 0 else "neutral")), 0

    sent_res = df_news_all[["EVENT_TYPE", "text_low"]].apply(evaluate_financial_sentiment, axis=1)
    df_news_all["SENTIMENT_SCORE"] = [x[0] for x in sent_res]
    df_news_all["SENTIMENT_LABEL"] = [x[1] for x in sent_res]
    df_news_all["IS_VOL_ALERT"] = [x[2] for x in sent_res]


    df_news_all["CHAR_COUNT"] = df_news_all.raw_text.str.len()
    df_news_all["WORD_COUNT"] = df_news_all.raw_text.str.split().str.len()
    df_news_all["ANNOTATION_METHOD"] = "dictionary_v2_unvalidated"
    # Keep both normalized tokens and lemma text; cache repeated token analyses.
    from functools import lru_cache
    import pymorphy3
    morph = pymorphy3.MorphAnalyzer()
    @lru_cache(maxsize=60000)
    def lemma(word):
        return morph.parse(word)[0].normal_form if re.search("[а-яё]", word) else word
    df_news_all["TEXT_LEMMA"] = df_news_all.TEXT_CLEAN.map(lambda t: " ".join(lemma(w) for w in t.split()))
    return df_news_all


def aggregate_news(annotated, calendar, tickers):
    n = annotated[annotated.TRADEDATE.notna()].copy()
    market = n.groupby("TRADEDATE", as_index=False).agg(
        NEWS_COUNT_DAILY=("id", "size"), NEWS_SENTIMENT_MEAN=("SENTIMENT_SCORE", "mean"),
        NEWS_SENTIMENT_STD=("SENTIMENT_SCORE", "std"), NEWS_VOL_ALERT_COUNT=("IS_VOL_ALERT", "sum"),
        NEWS_CORRIDOR_UP_COUNT=("EVENT_TYPE", lambda x: x.eq("corridor_up").sum()),
        NEWS_CORRIDOR_DOWN_COUNT=("EVENT_TYPE", lambda x: x.eq("corridor_down").sum()))
    t = n[n.TICKERS_LIST.map(len).gt(0)].explode("TICKERS_LIST").rename(columns={"TICKERS_LIST": "SECID"})
    ticker = t.groupby(["SECID", "TRADEDATE"], as_index=False).agg(
        TICKER_NEWS_COUNT=("id", "size"), TICKER_NEWS_SENTIMENT=("SENTIMENT_SCORE", "mean"),
        TICKER_VOL_ALERT=("IS_VOL_ALERT", "max"))
    s = n[n.SECTORS_LIST.map(len).gt(0)].explode("SECTORS_LIST").rename(columns={"SECTORS_LIST": "SECTOR_CODE"})
    sector = s.groupby(["SECTOR_CODE", "TRADEDATE"], as_index=False).agg(
        SECTOR_NEWS_COUNT=("id", "size"), SECTOR_NEWS_SENTIMENT=("SENTIMENT_SCORE", "mean"))
    result = {"market": dense_news(market, calendar),
              "ticker": dense_news(ticker, calendar, ("SECID", sorted(tickers))),
              "sector": dense_news(sector, calendar, ("SECTOR_CODE", sorted(SECTOR_NAMES)))}
    if int(result["market"].NEWS_COUNT_DAILY.sum()) != len(n):
        raise ValueError("News lost during calendar aggregation")
    return result


def vectorize_for_eda(annotated):
    """Исследовательская векторизация. Fit для ML делается только внутри train."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2), min_df=5,
                               stop_words=["и", "в", "на", "с", "по", "о", "от", "для", "пао", "ао"])
    matrix = vectorizer.fit_transform(annotated.TEXT_LEMMA)
    svd = TruncatedSVD(n_components=10, random_state=42)
    projection = svd.fit_transform(matrix)
    return matrix, projection, float(svd.explained_variance_ratio_.sum())
