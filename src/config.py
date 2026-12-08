"""Параметры фиксированного исследовательского окна."""
DATE_FROM = "2023-11-27"

DATE_TILL = "2026-11-26"

CBR_FROM = "24/11/2023"

CBR_TILL = "26/11/2026"

SECTOR_NAMES = {
    "MOEXOG": "Нефть и газ",
    "MOEXFN": "Финансы",
    "MOEXIT": "IT и телеком",
    "MOEXCN": "Потребительский сектор",
    "MOEXMM": "Металлургия и добыча",
}

SECTOR_TICKERS = {
    "MOEXOG": ["LKOH", "GAZP", "NVTK", "TATN", "ROSN", "SNGSP", "TRNFP", "BANEP", "SIBN"],
    "MOEXFN": ["T", "VTBR", "MOEX", "SBER", "CBOM", "SVCB", "DOMRF", "BSPB", "RENI"],
    "MOEXIT": ["OZON", "HEAD", "MTSS", "YDEX", "RTKM", "POSI", "CNRU", "VKCO", "ASTR"],
    "MOEXCN": ["X5", "MDMG", "LENT", "MGNT", "RAGR", "OZPH", "FIXR", "PRMD", "APTK"],
    "MOEXMM": ["PLZL", "GMKN", "CHMF", "NLMK", "RUAL", "MAGN", "ENPG", "ALRS", "UGLD"],
}

REDOMICILIATION_CHAINS = {
    "T": "TCSG",
    "YDEX": "YNDX",
    "X5": "FIVE",
    "HEAD": "HHRU",
    "CNRU": "CIAN",
}

TICKER_TO_SECTOR_CODE = {t: sec for sec, tks in SECTOR_TICKERS.items() for t in tks}

TICKER_TO_SECTOR_NAME = {t: SECTOR_NAMES[sec] for sec, tks in SECTOR_TICKERS.items() for t in tks}

SECTOR_INDEX_BOARDS = {
    "MOEXOG": "SNDX",
    "MOEXFN": "SNDX",
    "MOEXIT": "RTSI",
    "MOEXCN": "SNDX",
    "MOEXMM": "SNDX",
}
