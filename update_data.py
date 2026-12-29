"""IndiaPulse Quant — Warren Buffett Quality + Margin-of-Safety Scanner (NSE + BSE).

Two-stage funnel:
  Stage 1: Fast vectorized technical & liquidity screen across NSE + BSE-exclusive
           equities with *signed* volume accumulation (rewards buying volume,
           penalizes distribution/panic-selling volume).
  Stage 2: Warren Buffett fundamental deep dive on top finalists — economic moat
           (ROE & margins), balance sheet fortress (low debt for non-financials),
           free cash flow & earnings growth, margin of safety (Forward P/E, P/B,
           PEG, 52W pullback), dividend sustainability, directional accumulation,
           and macro fit (including Brent > $90 headwind checks).

Outputs drop-in compatible `data.json` for `index.html`.
"""

from __future__ import annotations

import io
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf

IST = timezone(timedelta(hours=5, minutes=30))

CONFIG: Dict[str, Any] = {
    "batch_size": 150,
    "batch_pause_sec": 0.4,
    "top_finalists": 40,          # Wider Stage 2 pool so Buffett fundamentals have real choice
    "output_picks": 10,
    "min_price_inr": 25.0,
    "min_avg_turnover_cr": 2.0,
    "min_history_days": 20,
    "max_rsi_blowoff": 80.0,
    "max_daily_drop_pct": -2.0,   # Tighter falling-knife filter (unless strong close recovery)
    "use_bse_exclusive": True,
    "output_path": "data.json",
    "bse_csv_fallback": "bse_equity.csv",
}

# Stage 1 weights: directional accumulation & clean trend (NO undirected panic volume!)
TECH_WEIGHTS: Dict[str, float] = {
    "mom_1d": 0.10,
    "mom_5d": 0.14,
    "mom_20d": 0.16,
    "signed_vol_accum": 0.22,     # Positive ONLY on green/accumulation days; penalizes red spikes
    "close_strength": 0.14,
    "trend_sma": 0.12,
    "rsi_quality": 0.12,
}

# Stage 2 weights: Warren Buffett Quality + Margin of Safety + Accumulation confirmation
FINAL_WEIGHTS: Dict[str, float] = {
    "moat_profitability": 0.25,   # ROE + operating margin + profit margin
    "balance_sheet": 0.15,        # Low D/E (non-financials) + current ratio
    "cashflow_growth": 0.15,      # FCF yield + earnings growth + revenue growth
    "margin_of_safety": 0.20,     # Forward/Trailing P/E, P/B, PEG, 52W pullback discount
    "dividend": 0.05,             # Dividend yield + sustainability
    "accumulation_trend": 0.15,   # Stage 1 signed technical/accumulation score
    "macro_fit": 0.05,            # Macro tailwinds / headwinds (crude, USDINR, Nifty breadth)
}

# Expanded liquid NSE fallback (Nifty 100 + high-quality midcaps) if NSE blocks cloud IP
FALLBACK_NSE_UNIVERSE: List[Tuple[str, str]] = [
    ("RELIANCE", "Reliance Industries"), ("TCS", "Tata Consultancy Services"),
    ("HDFCBANK", "HDFC Bank"), ("ICICIBANK", "ICICI Bank"),
    ("INFY", "Infosys"), ("BHARTIARTL", "Bharti Airtel"),
    ("ITC", "ITC Limited"), ("SBIN", "State Bank of India"),
    ("LT", "Larsen & Toubro"), ("HINDUNILVR", "Hindustan Unilever"),
    ("BAJFINANCE", "Bajaj Finance"), ("KOTAKBANK", "Kotak Mahindra Bank"),
    ("AXISBANK", "Axis Bank"), ("ASIANPAINT", "Asian Paints"),
    ("MARUTI", "Maruti Suzuki India"), ("SUNPHARMA", "Sun Pharmaceutical"),
    ("TITAN", "Titan Company"), ("ULTRACEMCO", "UltraTech Cement"),
    ("NTPC", "NTPC Limited"), ("POWERGRID", "Power Grid Corp"),
    ("HCLTECH", "HCL Technologies"), ("WIPRO", "Wipro"),
    ("TECHM", "Tech Mahindra"), ("LTIM", "LTIMindtree"),
    ("PERSISTENT", "Persistent Systems"), ("COFORGE", "Coforge"),
    ("M&M", "Mahindra & Mahindra"), ("TATAMOTORS", "Tata Motors"),
    ("BAJAJ-AUTO", "Bajaj Auto"), ("EICHERMOT", "Eicher Motors"),
    ("HEROMOTOCO", "Hero MotoCorp"), ("TVSMOTOR", "TVS Motor"),
    ("TATASTEEL", "Tata Steel"), ("JSWSTEEL", "JSW Steel"),
    ("HINDALCO", "Hindalco Industries"), ("COALINDIA", "Coal India"),
    ("ONGC", "ONGC"), ("BPCL", "Bharat Petroleum"),
    ("IOC", "Indian Oil Corp"), ("GAIL", "GAIL India"),
    ("CIPLA", "Cipla"), ("DRREDDY", "Dr. Reddy's Laboratories"),
    ("DIVISLAB", "Divi's Laboratories"), ("APOLLOHOSP", "Apollo Hospitals"),
    ("LUPIN", "Lupin"), ("AUROPHARMA", "Aurobindo Pharma"),
    ("TORNTPHARM", "Torrent Pharma"), ("NESTLEIND", "Nestle India"),
    ("BRITANNIA", "Britannia Industries"), ("TATACONSUM", "Tata Consumer Products"),
    ("DABUR", "Dabur India"), ("MARICO", "Marico"),
    ("GODREJCP", "Godrej Consumer Products"), ("COLPAL", "Colgate-Palmolive India"),
    ("PIDILITIND", "Pidilite Industries"), ("BERGEPAINT", "Berger Paints"),
    ("DMART", "Avenue Supermarts"), ("TRENT", "Trent"),
    ("INDIGO", "InterGlobe Aviation"), ("ADANIPORTS", "Adani Ports & SEZ"),
    ("ADANIENT", "Adani Enterprises"), ("GRASIM", "Grasim Industries"),
    ("SHREECEM", "Shree Cement"), ("AMBUJACEM", "Ambuja Cements"),
    ("HAVELLS", "Havells India"), ("SIEMENS", "Siemens India"),
    ("ABB", "ABB India"), ("CUMMINSIND", "Cummins India"),
    ("CGPOWER", "CG Power & Industrial"), ("BEL", "Bharat Electronics"),
    ("HAL", "Hindustan Aeronautics"), ("BHEL", "Bharat Heavy Electricals"),
    ("BAJAJFINSV", "Bajaj Finserv"), ("HDFCLIFE", "HDFC Life Insurance"),
    ("SBILIFE", "SBI Life Insurance"), ("ICICIGI", "ICICI Lombard"),
    ("ICICIPRULI", "ICICI Prudential Life"), ("CHOLAFIN", "Cholamandalam Investment"),
    ("SHRIRAMFIN", "Shriram Finance"), ("INDUSINDBK", "IndusInd Bank"),
    ("BANKBARODA", "Bank of Baroda"), ("PNB", "Punjab National Bank"),
    ("CANBK", "Canara Bank"), ("UNIONBANK", "Union Bank of India"),
    ("MUTHOOTFIN", "Muthoot Finance"), ("PFC", "Power Finance Corp"),
    ("RECLTD", "REC Limited"), ("IRCTC", "IRCTC"),
    ("INDHOTEL", "Indian Hotels"), ("JUBLFOOD", "Jubilant FoodWorks"),
    ("PAGEIND", "Page Industries"), ("POLYCAB", "Polycab India"),
    ("DIXON", "Dixon Technologies"), ("ASTRAL", "Astral"),
    ("SUPREMEIND", "Supreme Industries"), ("SRF", "SRF Limited"),
    ("PIIND", "PI Industries"), ("DEEPAKNTR", "Deepak Nitrite"),
    ("NAVINFLUOR", "Navin Fluorine"), ("VINATIORGA", "Vinati Organics"),
    ("TATAPOWER", "Tata Power"), ("TORNTPOWER", "Torrent Power"),
    ("VBL", "Varun Beverages"), ("ZOMATO", "Eternal / Zomato"),
    ("NYKAA", "FSN E-Commerce"), ("MAXHEALTH", "Max Healthcare"),
    ("MANKIND", "Mankind Pharma"), ("ALKEM", "Alkem Laboratories"),
    ("BIOCON", "Biocon"), ("GLENMARK", "Glenmark Pharma"),
    ("CONCOR", "Container Corp of India"), ("SOLARINDS", "Solar Industries"),
    ("TIINDIA", "Tube Investments"), ("LALPATHLAB", "Dr Lal PathLabs"),
    ("METROPOLIS", "Metropolis Healthcare"), ("CDSL", "CDSL"),
    ("BSE", "BSE Limited"), ("ANGELONE", "Angel One"),
    ("MCX", "Multi Commodity Exchange"), ("KFINTECH", "KFin Technologies"),
]


def clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, float(val)))


def safe_float(val: Any) -> Optional[float]:
    try:
        if val is None:
            return None
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def next_trading_day_label(now_ist: datetime) -> str:
    d = now_ist.date() + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d.strftime("%a, %d %b %Y")


def norm_company_name(name: str) -> str:
    s = str(name or "").lower()
    for token in ("limited", "ltd.", "ltd", "india", "the", ".", ",", "&", "-"):
        s = s.replace(token, " ")
    return " ".join(s.split())


def compute_rsi(close: pd.Series, period: int = 14) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    last = rsi.iloc[-1]
    if pd.isna(last) or not math.isfinite(float(last)):
        return 50.0
    return float(last)


def fetch_nse_symbols() -> List[Dict[str, str]]:
    url = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "text/csv,application/csv,text/plain,*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/",
    }
    try:
        sess = requests.Session()
        sess.headers.update(headers)
        try:
            sess.get("https://www.nseindia.com", timeout=8)
        except Exception:
            pass
        resp = sess.get(url, timeout=15)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        df.columns = [c.strip().upper() for c in df.columns]
        if "SERIES" in df.columns:
            df = df[df["SERIES"].astype(str).str.strip().isin(["EQ", "BE"])]
        out: List[Dict[str, str]] = []
        for _, row in df.iterrows():
            sym = str(row.get("SYMBOL", "")).strip()
            name = str(row.get("NAME OF COMPANY", sym)).strip()
            if not sym or not sym.isascii():
                continue
            out.append({
                "ticker": sym,
                "yf_symbol": f"{sym}.NS",
                "name": name,
                "exchange": "NSE",
            })
        if len(out) >= 500:
            print(f"[Universe] Loaded {len(out)} NSE equities from EQUITY_L.csv")
            return out
        print(f"[Universe] NSE CSV too small ({len(out)}); using expanded fallback ({len(FALLBACK_NSE_UNIVERSE)})")
    except Exception as exc:
        print(f"[Universe] NSE CSV fetch failed ({exc}); using expanded fallback ({len(FALLBACK_NSE_UNIVERSE)})")

    return [
        {"ticker": sym, "yf_symbol": f"{sym}.NS", "name": name, "exchange": "NSE"}
        for sym, name in FALLBACK_NSE_UNIVERSE
    ]


def fetch_bse_exclusive_symbols(nse_names_norm: set) -> List[Dict[str, str]]:
    if not CONFIG["use_bse_exclusive"]:
        return []

    csv_path = CONFIG["bse_csv_fallback"]
    if csv_path and os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            cols = {c.lower().strip(): c for c in df.columns}
            id_col = next((cols[k] for k in cols if "security id" in k or "symbol" in k), None)
            code_col = next((cols[k] for k in cols if "code" in k or "scrip" in k), None)
            name_col = next((cols[k] for k in cols if "issuer" in k or "name" in k), None)
            out: List[Dict[str, str]] = []
            for _, row in df.iterrows():
                cname = str(row.get(name_col, "")).strip() if name_col else ""
                if norm_company_name(cname) in nse_names_norm:
                    continue
                sec_id = str(row.get(id_col, "")).strip() if id_col else ""
                code = str(row.get(code_col, "")).strip() if code_col else ""
                yf_base = sec_id or code
                if not yf_base or not yf_base.isascii():
                    continue
                out.append({
                    "ticker": yf_base,
                    "yf_symbol": f"{yf_base}.BO",
                    "name": cname or yf_base,
                    "exchange": "BSE",
                })
            print(f"[Universe] Loaded {len(out)} BSE-exclusive equities from {csv_path}")
            return out
        except Exception as exc:
            print(f"[Universe] Local BSE CSV read failed: {exc}")

    try:
        from bsedata.bse import BSE  # type: ignore

        bse = BSE(update_codes=True)
        codes = bse.getScripCodes() or {}
        out = []
        skip_words = ("BOND", "NCD", "DEBENTURE", "G-SEC", "TBILL", "SDL")
        for scrip_code, company_name in codes.items():
            cname_up = str(company_name or "").upper()
            if any(w in cname_up for w in skip_words):
                continue
            if norm_company_name(company_name) in nse_names_norm:
                continue
            code = str(scrip_code).strip()
            if not code:
                continue
            out.append({
                "ticker": code,
                "yf_symbol": f"{code}.BO",
                "name": str(company_name).strip(),
                "exchange": "BSE",
            })
        print(f"[Universe] Loaded {len(out)} BSE-exclusive equities via bsedata")
        return out
    except Exception as exc:
        print(f"[Universe] bsedata unavailable ({exc}); continuing with NSE only")
        return []


def fetch_macro_snapshot() -> Dict[str, float]:
    defaults = {
        "nifty_chg": 0.0,
        "sp500_chg": 0.0,
        "nasdaq_chg": 0.0,
        "usdinr": 86.0,
        "usdinr_chg": 0.0,
        "brent": 75.0,
        "us10y": 4.5,
    }
    mapping = {
        "nifty_chg": "^NSEI",
        "sp500_chg": "^GSPC",
        "nasdaq_chg": "^IXIC",
        "usdinr": "INR=X",
        "brent": "BZ=F",
        "us10y": "^TNX",
    }
    out = dict(defaults)
    for key, sym in mapping.items():
        try:
            hist = yf.Ticker(sym).history(period="5d", interval="1d")
            if hist is None or hist.empty or "Close" not in hist:
                continue
            closes = hist["Close"].dropna()
            if len(closes) == 0:
                continue
            last = float(closes.iloc[-1])
            prev = float(closes.iloc[-2]) if len(closes) >= 2 else last
            chg = ((last - prev) / prev * 100.0) if prev > 0 else 0.0
            if key in ("nifty_chg", "sp500_chg", "nasdaq_chg"):
                out[key] = round(chg, 2)
            elif key == "usdinr":
                out["usdinr"] = round(last, 2)
                out["usdinr_chg"] = round(chg, 2)
            else:
                out[key] = round(last, 2)
        except Exception:
            continue
    print(f"[Macro] {out}")
    return out


def extract_ticker_df(data: pd.DataFrame, sym: str, batch_len: int) -> Optional[pd.DataFrame]:
    if data is None or data.empty:
        return None
    try:
        if batch_len == 1:
            return data.dropna(subset=["Close"])
        if isinstance(data.columns, pd.MultiIndex):
            if sym in data.columns.get_level_values(0):
                sub = data[sym]
            elif sym in data.columns.get_level_values(1):
                sub = data.xs(sym, axis=1, level=1)
            else:
                return None
            return sub.dropna(subset=["Close"])
        return None
    except Exception:
        return None


def score_stage1(df: pd.DataFrame) -> Optional[Dict[str, float]]:
    if df is None or len(df) < CONFIG["min_history_days"]:
        return None
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    vol = df["Volume"].astype(float).fillna(0.0)

    ltp = float(close.iloc[-1])
    prev = float(close.iloc[-2])
    if not (math.isfinite(ltp) and math.isfinite(prev)) or ltp < CONFIG["min_price_inr"] or prev <= 0:
        return None

    avg_vol_20 = float(vol.tail(20).mean())
    last_vol = float(vol.iloc[-1])
    avg_turnover_cr = (avg_vol_20 * ltp) / 1e7
    if avg_turnover_cr < CONFIG["min_avg_turnover_cr"]:
        return None

    ret_1d = ((ltp - prev) / prev) * 100.0
    rsi = compute_rsi(close, 14)
    if rsi > CONFIG["max_rsi_blowoff"]:
        return None

    day_high = float(high.iloc[-1])
    day_low = float(low.iloc[-1])
    rng = day_high - day_low
    close_strength = ((ltp - day_low) / rng) if rng > 0 else 0.5

    # Reject falling knives unless buyers clearly reclaimed >= 70% of intraday range
    if ret_1d < CONFIG["max_daily_drop_pct"] and close_strength < 0.70:
        return None

    ret_5d = ((ltp / float(close.iloc[-6])) - 1.0) * 100.0 if len(close) >= 6 else ret_1d
    ret_20d = ((ltp / float(close.iloc[-21])) - 1.0) * 100.0 if len(close) >= 21 else ret_5d
    vol_ratio = (last_vol / avg_vol_20) if avg_vol_20 > 0 else 1.0

    sma20 = float(close.tail(20).mean())
    sma50 = float(close.tail(50).mean()) if len(close) >= 50 else sma20
    support = float(min(day_low, low.tail(5).min()))
    resistance_60 = float(high.tail(60).max())

    # Sub-scores (0..100)
    mom_1d = clamp(50.0 + ret_1d * 7.5)
    mom_5d = clamp(50.0 + ret_5d * 4.0)
    mom_20d = clamp(50.0 + ret_20d * 2.0)

    # FIXED: Signed volume accumulation — heavy volume on down days SUBTRACTS points!
    if ret_1d >= 0.0:
        signed_vol_accum = clamp(50.0 + (vol_ratio - 1.0) * 35.0)
    else:
        # Distribution penalty: selling on high volume drops score steeply
        signed_vol_accum = clamp(45.0 - max(0.0, vol_ratio - 0.8) * 35.0 - abs(ret_1d) * 5.0)

    close_str_sc = clamp(close_strength * 100.0)
    trend_sma = clamp(50.0 + ((ltp / sma20 - 1.0) * 280.0) + ((sma20 / sma50 - 1.0) * 180.0))

    if 45.0 <= rsi <= 68.0:
        rsi_quality = 90.0 - abs(rsi - 56.5) * 1.2
    elif rsi < 45.0:
        # Mild pullback in a quality stock is okay; deep oversold gets modest score
        rsi_quality = clamp(45.0 + (rsi - 25.0) * 1.8)
    else:
        rsi_quality = clamp(80.0 - (rsi - 68.0) * 4.5)

    tech_score = (
        TECH_WEIGHTS["mom_1d"] * mom_1d
        + TECH_WEIGHTS["mom_5d"] * mom_5d
        + TECH_WEIGHTS["mom_20d"] * mom_20d
        + TECH_WEIGHTS["signed_vol_accum"] * signed_vol_accum
        + TECH_WEIGHTS["close_strength"] * close_str_sc
        + TECH_WEIGHTS["trend_sma"] * trend_sma
        + TECH_WEIGHTS["rsi_quality"] * rsi_quality
    )

    return {
        "ltp": ltp,
        "ret_1d": ret_1d,
        "ret_5d": ret_5d,
        "ret_20d": ret_20d,
        "vol_ratio": vol_ratio,
        "avg_turnover_cr": avg_turnover_cr,
        "rsi": rsi,
        "close_strength": close_strength,
        "sma20": sma20,
        "sma50": sma50,
        "support": support,
        "resistance_60": resistance_60,
        "tech_score": tech_score,
    }


def run_stage1_scan(universe: List[Dict[str, str]]) -> Tuple[List[Dict[str, Any]], int]:
    passed: List[Dict[str, Any]] = []
    bs = CONFIG["batch_size"]
    for i in range(0, len(universe), bs):
        batch = universe[i : i + bs]
        yf_syms = [x["yf_symbol"] for x in batch]
        try:
            data = yf.download(
                yf_syms,
                period="3mo",
                interval="1d",
                group_by="ticker",
                threads=True,
                progress=False,
                auto_adjust=False,
            )
        except Exception as exc:
            print(f"[Stage1] Batch {i // bs + 1} failed: {exc}")
            continue

        for item in batch:
            sub = extract_ticker_df(data, item["yf_symbol"], len(yf_syms))
            metrics = score_stage1(sub)
            if metrics is not None:
                merged = dict(item)
                merged.update(metrics)
                passed.append(merged)

        if CONFIG["batch_pause_sec"] > 0 and i + bs < len(universe):
            time.sleep(CONFIG["batch_pause_sec"])

    passed.sort(key=lambda x: x["tech_score"], reverse=True)
    return passed[: CONFIG["top_finalists"]], len(passed)


def is_financial_sector(sector: str, industry: str) -> bool:
    txt = f"{sector} {industry}".lower()
    return any(k in txt for k in ("bank", "financial", "insurance", "credit", "nbfc", "capital market"))


def score_moat_profitability(info: Dict[str, Any]) -> Tuple[float, Optional[float], Optional[float], Optional[float]]:
    """Buffett Pillar 1: Durable economic moat via high ROE & strong operating/net margins."""
    roe = safe_float(info.get("returnOnEquity"))
    op_m = safe_float(info.get("operatingMargins"))
    net_m = safe_float(info.get("profitMargins"))

    # ROE score (0..100): >=25% -> 95+, 15% -> 70, <8% -> weak
    if roe is None:
        roe_sc = 48.0
    else:
        roe_pct = roe * 100.0 if abs(roe) <= 2.5 else roe
        roe_sc = clamp(25.0 + roe_pct * 3.0)

    if op_m is None:
        op_sc = 50.0
    else:
        op_pct = op_m * 100.0 if abs(op_m) <= 1.5 else op_m
        op_sc = clamp(25.0 + op_pct * 2.8)

    if net_m is None:
        net_sc = 50.0
    else:
        net_pct = net_m * 100.0 if abs(net_m) <= 1.5 else net_m
        net_sc = clamp(25.0 + net_pct * 3.5)

    score = 0.45 * roe_sc + 0.30 * op_sc + 0.25 * net_sc
    roe_out = (roe * 100.0 if abs(roe) <= 2.5 else roe) if roe is not None else None
    op_out = (op_m * 100.0 if abs(op_m) <= 1.5 else op_m) if op_m is not None else None
    net_out = (net_m * 100.0 if abs(net_m) <= 1.5 else net_m) if net_m is not None else None
    return clamp(score), roe_out, op_out, net_out


def score_balance_sheet(info: Dict[str, Any], is_fin: bool) -> Tuple[float, Optional[float], Optional[float]]:
    """Buffett Pillar 2: Financial fortress (low leverage for non-banks, solid liquidity)."""
    de = safe_float(info.get("debtToEquity"))
    cr = safe_float(info.get("currentRatio"))

    if is_fin:
        # Banks/NBFCs naturally carry leverage; evaluate neutrally unless missing
        return 62.0, de, cr

    if de is None:
        de_sc = 55.0
    elif de <= 20:
        de_sc = 95.0
    elif de <= 50:
        de_sc = 82.0
    elif de <= 100:
        de_sc = 62.0
    elif de <= 150:
        de_sc = 40.0
    else:
        de_sc = 20.0

    if cr is None:
        cr_sc = 55.0
    elif cr >= 1.8:
        cr_sc = 92.0
    elif cr >= 1.2:
        cr_sc = 75.0
    elif cr >= 0.9:
        cr_sc = 52.0
    else:
        cr_sc = 30.0

    return clamp(0.65 * de_sc + 0.35 * cr_sc), de, cr


def score_cashflow_growth(info: Dict[str, Any], is_fin: bool) -> Tuple[float, Optional[float], Optional[float], Optional[float]]:
    """Buffett Pillar 3: Real free cash flow generation & consistent earnings/revenue compounding."""
    fcf = safe_float(info.get("freeCashflow"))
    mcap = safe_float(info.get("marketCap"))
    eg = safe_float(info.get("earningsGrowth"))
    rg = safe_float(info.get("revenueGrowth"))

    fcf_yield_pct: Optional[float] = None
    if is_fin:
        fcf_sc = 60.0
    elif fcf is not None and mcap is not None and mcap > 0:
        fcf_yield_pct = (fcf / mcap) * 100.0
        if fcf_yield_pct >= 5.0:
            fcf_sc = 95.0
        elif fcf_yield_pct >= 2.5:
            fcf_sc = 80.0
        elif fcf_yield_pct > 0.0:
            fcf_sc = 65.0
        else:
            fcf_sc = 28.0
    else:
        fcf_sc = 50.0

    eg_pct = (eg * 100.0) if (eg is not None and abs(eg) <= 5.0) else eg
    rg_pct = (rg * 100.0) if (rg is not None and abs(rg) <= 5.0) else rg

    eg_sc = clamp(50.0 + eg_pct * 1.8) if eg_pct is not None else 50.0
    rg_sc = clamp(50.0 + rg_pct * 2.2) if rg_pct is not None else 50.0

    return clamp(0.40 * fcf_sc + 0.35 * eg_sc + 0.25 * rg_sc), fcf_yield_pct, eg_pct, rg_pct


def score_margin_of_safety(info: Dict[str, Any], ltp: float) -> Tuple[float, Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Buffett Pillar 4: Reasonable price & margin of safety (Forward/Trailing P/E, P/B, PEG, 52W pullback)."""
    trail_pe = safe_float(info.get("trailingPE"))
    fwd_pe = safe_float(info.get("forwardPE"))
    pb = safe_float(info.get("priceToBook"))
    peg = safe_float(info.get("pegRatio"))
    high_52 = safe_float(info.get("fiftyTwoWeekHigh"))

    pe_used = fwd_pe if (fwd_pe is not None and 0 < fwd_pe < 200) else (trail_pe if (trail_pe is not None and trail_pe > 0) else None)
    if pe_used is None:
        pe_sc = 45.0
    elif pe_used <= 15:
        pe_sc = 95.0
    elif pe_used <= 22:
        pe_sc = 84.0
    elif pe_used <= 30:
        pe_sc = 70.0
    elif pe_used <= 42:
        pe_sc = 52.0
    elif pe_used <= 60:
        pe_sc = 34.0
    else:
        pe_sc = 18.0

    if pb is None or pb <= 0:
        pb_sc = 50.0
    elif pb <= 2.5:
        pb_sc = 90.0
    elif pb <= 4.5:
        pb_sc = 72.0
    elif pb <= 8.0:
        pb_sc = 52.0
    else:
        pb_sc = 30.0

    if peg is None or peg <= 0:
        peg_sc = 50.0
    elif peg <= 1.2:
        peg_sc = 92.0
    elif peg <= 2.0:
        peg_sc = 72.0
    elif peg <= 3.0:
        peg_sc = 48.0
    else:
        peg_sc = 28.0

    # Reward sensible 5%–22% pullback from 52W high (not chasing euphoric tops or broken crashes)
    drawdown_pct: Optional[float] = None
    if high_52 and high_52 > 0:
        drawdown_pct = ((ltp - high_52) / high_52) * 100.0
        if -22.0 <= drawdown_pct <= -4.0:
            dd_sc = 82.0
        elif -4.0 < drawdown_pct <= 0.0:
            dd_sc = 64.0
        elif -35.0 <= drawdown_pct < -22.0:
            dd_sc = 58.0
        else:
            dd_sc = 40.0
    else:
        dd_sc = 50.0

    score = 0.45 * pe_sc + 0.20 * pb_sc + 0.20 * peg_sc + 0.15 * dd_sc
    return clamp(score), fwd_pe, pb, peg, drawdown_pct


def macro_sector_score(sector: str, industry: str, ticker: str, macro: Dict[str, float]) -> Tuple[float, List[str], List[str]]:
    score = 55.0
    notes: List[str] = []
    warnings: List[str] = []
    txt = f"{sector} {industry}".lower()
    sym = ticker.upper()

    brent = macro.get("brent", 75.0)
    usdinr_chg = macro.get("usdinr_chg", 0.0)
    nasdaq_chg = macro.get("nasdaq_chg", 0.0)
    nifty_chg = macro.get("nifty_chg", 0.0)

    if any(k in txt for k in ("tech", "software", "it services")):
        if nasdaq_chg > 0:
            score += 14.0
            notes.append(f"IT tailwind: Nasdaq closed +{nasdaq_chg:.2f}%.")
        if usdinr_chg > 0.15:
            score += 10.0
            notes.append(f"Rupee softness ({macro['usdinr']:.2f}) supports IT export margins.")
    elif any(k in txt for k in ("health", "pharma")):
        score += 10.0
        notes.append("Defensive healthcare/pharma demand cushions broader market swings.")
        if usdinr_chg > 0.15:
            score += 8.0
    elif sym in ("BPCL", "IOC", "HINDPETRO", "ASIANPAINT", "BERGEPAINT", "INDIGO"):
        if brent >= 88.0:
            score -= 22.0
            warnings.append(f"Brent crude at ${brent:.2f}/bbl pressures input/refining margins.")
        elif brent <= 78.0:
            score += 12.0
            notes.append(f"Benign crude (${brent:.2f}/bbl) supports margin expansion.")
    elif any(k in txt for k in ("bank", "financial")):
        if nifty_chg >= 0:
            score += 10.0
            notes.append("Positive benchmark breadth supports financials.")
        elif nifty_chg <= -0.35:
            score -= 10.0
            warnings.append(f"Weak Nifty session ({nifty_chg:.2f}%) weighs on high-beta financials.")
    elif any(k in txt for k in ("utility", "power")):
        score += 6.0
        notes.append("Regulated utility cash flows offer defensive stability.")
    elif any(k in txt for k in ("auto", "vehicle")):
        if brent < 85.0:
            score += 8.0
        elif brent >= 90.0:
            score -= 8.0
            warnings.append(f"Elevated crude (${brent:.2f}/bbl) is a near-term sentiment drag for autos.")

    return clamp(score), notes, warnings


def parse_news(tk: yf.Ticker) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    try:
        raw_news = getattr(tk, "news", None) or []
        for entry in raw_news[:4]:
            content = entry.get("content") if isinstance(entry, dict) else None
            if isinstance(content, dict):
                title = str(content.get("title") or entry.get("title") or "").strip()
                prov = content.get("provider") or {}
                pub = str(prov.get("displayName") or entry.get("publisher") or "Market News").strip()
                canon = content.get("canonicalUrl") or content.get("clickThroughUrl") or {}
                url = str(canon.get("url") or entry.get("link") or "").strip()
            elif isinstance(entry, dict):
                title = str(entry.get("title") or "").strip()
                pub = str(entry.get("publisher") or "Market News").strip()
                url = str(entry.get("link") or "").strip()
            else:
                continue
            if not title:
                continue
            items.append({
                "title": title[:160],
                "publisher": pub[:40],
                "url": url,
            })
            if len(items) >= 3:
                break
    except Exception:
        pass
    return items


def enrich_and_rank_finalists(finalists: List[Dict[str, Any]], macro: Dict[str, float]) -> List[Dict[str, Any]]:
    picks: List[Dict[str, Any]] = []
    for item in finalists:
        yf_sym = item["yf_symbol"]
        try:
            tk = yf.Ticker(yf_sym)
            info = tk.info or {}
        except Exception:
            tk = None
            info = {}

        ltp = item["ltp"]
        chg = item["ret_1d"]
        ret_5d = item["ret_5d"]
        vol_ratio = item["vol_ratio"]
        avg_turnover_cr = item["avg_turnover_cr"]
        rsi = item["rsi"]
        close_strength = item["close_strength"]
        sma20 = item["sma20"]
        sma50 = item["sma50"]

        name = str(info.get("shortName") or info.get("longName") or item["name"]).strip()
        sector = str(info.get("sector") or info.get("industry") or "Indian Equities").strip()
        industry = str(info.get("industry") or "").strip()
        is_fin = is_financial_sector(sector, industry)

        pe_val = safe_float(info.get("trailingPE"))
        if pe_val is not None and pe_val <= 0:
            pe_val = None
        eps_val = safe_float(info.get("trailingEps"))

        div_raw = safe_float(info.get("dividendYield"))
        div_pct = (div_raw * 100.0 if div_raw < 0.25 else div_raw) if (div_raw is not None and div_raw >= 0) else 0.0
        div_sc = clamp(div_pct * 22.0 + 25.0)

        mcap_raw = safe_float(info.get("marketCap"))
        mcap_cr = round(mcap_raw / 1e7, 0) if (mcap_raw is not None and mcap_raw > 0) else None
        high_52 = safe_float(info.get("fiftyTwoWeekHigh"))
        low_52 = safe_float(info.get("fiftyTwoWeekLow"))

        # Warren Buffett pillars
        moat_sc, roe_pct, op_m_pct, net_m_pct = score_moat_profitability(info)
        bs_sc, de_val, cr_val = score_balance_sheet(info, is_fin)
        cf_sc, fcf_yield_pct, eg_pct, rg_pct = score_cashflow_growth(info, is_fin)
        mos_sc, fwd_pe, pb_val, peg_val, dd_pct = score_margin_of_safety(info, ltp)
        macro_sc, macro_notes, macro_warnings = macro_sector_score(sector, industry, item["ticker"], macro)

        final_score = (
            FINAL_WEIGHTS["moat_profitability"] * moat_sc
            + FINAL_WEIGHTS["balance_sheet"] * bs_sc
            + FINAL_WEIGHTS["cashflow_growth"] * cf_sc
            + FINAL_WEIGHTS["margin_of_safety"] * mos_sc
            + FINAL_WEIGHTS["dividend"] * div_sc
            + FINAL_WEIGHTS["accumulation_trend"] * item["tech_score"]
            + FINAL_WEIGHTS["macro_fit"] * macro_sc
        )

        # Categories
        cats: List[str] = []
        if (roe_pct is not None and roe_pct >= 16) or (pe_val is not None and pe_val <= 24) or (fwd_pe is not None and fwd_pe <= 22) or div_pct >= 2.0:
            cats.append("Value")
        if chg >= 0.7 or (vol_ratio >= 1.3 and chg > 0) or ret_5d >= 2.5:
            cats.append("Momentum")
        if any(k in f"{sector} {industry}".lower() for k in ("tech", "software", "health", "pharma")):
            cats.append("Exporter")
        if not cats:
            cats.append("Value")

        # Tag (priority order)
        if moat_sc >= 72 and mos_sc >= 65:
            tag = "Buffett Value"
        elif moat_sc >= 72 and cf_sc >= 68:
            tag = "Quality Compounder"
        elif vol_ratio >= 1.5 and chg >= 1.0:
            tag = "Accumulation Setup"
        elif final_score >= 70:
            tag = "Strong Conviction"
        elif "Value" in cats and (pe_val or 99) <= 22:
            tag = "Value Pick"
        else:
            tag = "Momentum Pick"

        # Analyst thesis (Buffett-first reasoning)
        bull_points: List[str] = []
        if roe_pct is not None and roe_pct >= 15:
            margin_note = f" with {op_m_pct:.1f}% operating margin" if op_m_pct is not None else ""
            bull_points.append(f"Strong economic moat: {roe_pct:.1f}% ROE{margin_note}.")
        if not is_fin and de_val is not None and de_val <= 50:
            fcf_note = f" and {fcf_yield_pct:.1f}% FCF yield" if (fcf_yield_pct is not None and fcf_yield_pct > 0) else ""
            bull_points.append(f"Fortress balance sheet: Debt/Equity {de_val:.0f}%{fcf_note}.")
        elif fcf_yield_pct is not None and fcf_yield_pct >= 2.5:
            bull_points.append(f"Healthy cash generation ({fcf_yield_pct:.1f}% free cash flow yield).")

        pe_disp = fwd_pe if (fwd_pe is not None and 0 < fwd_pe < 200) else pe_val
        if pe_disp is not None and pe_disp <= 26:
            lbl = "forward P/E" if (fwd_pe is not None and pe_disp == fwd_pe) else "trailing P/E"
            dd_txt = f", {abs(dd_pct):.1f}% below 52W high" if (dd_pct is not None and dd_pct <= -4) else ""
            bull_points.append(f"Margin of safety at {pe_disp:.1f}x {lbl}{dd_txt}.")
        elif div_pct >= 2.0:
            bull_points.append(f"Strong {div_pct:.2f}% dividend yield cushions downside.")

        if eg_pct is not None and eg_pct >= 12:
            bull_points.append(f"Earnings compounding at +{eg_pct:.1f}% YoY.")
        if chg >= 0.8 and close_strength >= 0.6:
            vol_txt = f" on {vol_ratio:.2f}x avg volume" if vol_ratio >= 1.25 else ""
            bull_points.append(f"Accumulation confirmation: +{chg:.2f}% close ({close_strength*100:.0f}% intraday strength){vol_txt}.")
        elif ltp > sma20 >= sma50:
            bull_points.append(f"Trading above both SMA20 (₹{sma20:,.1f}) and SMA50 (₹{sma50:,.1f}), confirming uptrend.")

        bull_points.extend(macro_notes[:1])
        news = parse_news(tk) if tk is not None else []
        if news:
            bull_points.append(f"Latest news: {news[0]['title']}")

        # Risks
        risks: List[str] = list(macro_warnings)
        if pe_val is not None and pe_val >= 42:
            risks.append(f"Elevated {pe_val:.1f}x trailing P/E leaves less margin of safety on earnings misses.")
        if chg < 0 and vol_ratio >= 1.4:
            risks.append(f"Selling pressure seen today ({chg:.2f}% on {vol_ratio:.2f}x volume); wait for stabilization.")
        if rsi >= 68:
            risks.append(f"RSI at {rsi:.1f} is approaching overbought territory; consider staggered entries.")
        if avg_turnover_cr < 15:
            risks.append(f"Moderate liquidity (₹{avg_turnover_cr:.1f} Cr/day avg); use limit orders.")
        if not is_fin and de_val is not None and de_val > 120:
            risks.append(f"Higher leverage (Debt/Equity ~{de_val:.0f}%), sensitive to interest rates.")
        if not risks:
            risks.append("Broad market or overnight global cues can sway short-term prices regardless of business quality.")

        resistance = high_52 if (high_52 and high_52 > ltp) else item["resistance_60"]
        reason = bull_points[0] if bull_points else f"Scored {final_score:.0f}/100 on Buffett quality & margin-of-safety screen."

        picks.append({
            "rank": 0,
            "ticker": item["ticker"],
            "exchange": item["exchange"],
            "name": name,
            "sector": sector,
            "tag": tag,
            "cat": cats,
            "score": int(round(clamp(final_score))),
            "ltp": round(ltp, 2),
            "chg": round(chg, 2),
            "ret_5d": round(ret_5d, 2),
            "vol_ratio": round(vol_ratio, 2),
            "turnover_cr": round(avg_turnover_cr, 1),
            "rsi": round(rsi, 1),
            "pe": round(pe_val, 1) if pe_val is not None else 0.0,
            "eps": round(eps_val, 2) if eps_val is not None else None,
            "div": round(div_pct, 2),
            "mcap_cr": mcap_cr,
            "support": round(item["support"], 2),
            "resistance": round(resistance, 2),
            "high_52": round(high_52, 2) if high_52 is not None else None,
            "low_52": round(low_52, 2) if low_52 is not None else None,
            "reason": reason,
            "thesis": bull_points[:4],
            "risks": risks[:3],
            "news": news,
        })

    picks.sort(key=lambda x: x["score"], reverse=True)
    top_picks = picks[: CONFIG["output_picks"]]
    for idx, p in enumerate(top_picks, start=1):
        p["rank"] = idx
    return top_picks


def main() -> None:
    t0 = time.time()
    now_ist = datetime.now(IST)

    nse_list = fetch_nse_symbols()
    nse_names_norm = {norm_company_name(x["name"]) for x in nse_list}
    bse_only = fetch_bse_exclusive_symbols(nse_names_norm)
    full_universe = nse_list + bse_only

    macro = fetch_macro_snapshot()
    finalists, liquid_passed = run_stage1_scan(full_universe)
    picks = enrich_and_rank_finalists(finalists, macro)
    runtime_sec = round(time.time() - t0, 1)

    payload = {
        "updated_at": now_ist.strftime("%d %b %Y, %H:%M IST"),
        "next_session": next_trading_day_label(now_ist),
        "stats": {
            "nse_count": len(nse_list),
            "bse_exclusive_count": len(bse_only),
            "total_scanned": len(full_universe),
            "liquid_passed": liquid_passed,
            "deep_analyzed": len(finalists),
            "final_picks": len(picks),
            "runtime_sec": runtime_sec,
        },
        "macro": macro,
        "picks": picks,
    }

    with open(CONFIG["output_path"], "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(
        f"[Done] Wrote {len(picks)} Buffett-screened picks to {CONFIG['output_path']} "
        f"(scanned={len(full_universe)}, liquid={liquid_passed}, finalists={len(finalists)}, {runtime_sec}s)"
    )


if __name__ == "__main__":
    main()