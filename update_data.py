#!/usr/bin/env python3
"""
IndiaPulse Quant — Full NSE + BSE Market Scanner (5,000+ Equities)
------------------------------------------------------------------
Keep this file in a PRIVATE repository so your scoring weights,
filters, and ranking logic stay hidden from website visitors.

Only the final top picks and plain-English analyst reasons are
written to `data.json` for your public GitHub Pages frontend.
"""

from __future__ import annotations

import io
import json
import math
import os
import time
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf

IST = timezone(timedelta(hours=5, minutes=30))

# ==============================================================================
# PRIVATE CONFIGURATION & QUANT WEIGHTS (NEVER EXPOSED IN FRONTEND)
# ==============================================================================
CONFIG = {
    "batch_size": 150,            # Tickers per batched yfinance OHLCV request
    "batch_pause_sec": 0.4,       # Gentle pacing between batches
    "top_finalists": 25,          # Deep fundamental + news scan count
    "output_picks": 10,           # Final clean shortlist displayed on website
    "min_price_inr": 25.0,        # Filter out sub-₹25 penny stocks
    "min_avg_turnover_cr": 2.0,   # Min 20-day avg daily traded value (₹ Cr)
    "min_history_days": 20,       # Need at least 20 sessions for indicators
    "max_rsi_blowoff": 84.0,      # Avoid chasing extreme overbought spikes
    "use_bse_exclusive": True,    # Add BSE-only stocks on top of NSE (~5,000+)
    "output_path": "data.json",
    "bse_csv_fallback": "bse_equity.csv",  # Optional manual BSE CSV drop-in
}

# Private multi-factor weights (Stage 1 Technical + Stage 2 Fundamental/Macro)
TECH_WEIGHTS = {
    "mom_1d": 0.14,
    "mom_5d": 0.18,
    "mom_20d": 0.16,
    "vol_surge": 0.18,
    "close_strength": 0.14,
    "trend_sma": 0.10,
    "rsi_quality": 0.10,
}

FINAL_WEIGHTS = {
    "tech_score": 0.62,
    "valuation": 0.16,
    "dividend": 0.08,
    "macro_fit": 0.14,
}

SECTOR_MACRO_KEYWORDS = {
    "IT": ("Information Technology", "Technology", "Software"),
    "PHARMA": ("Healthcare", "Pharma", "Biotech", "Drug"),
    "BANK": ("Financial", "Bank", "NBFC", "Insurance"),
    "POWER": ("Utilities", "Power", "Energy", "Renewable"),
    "AUTO": ("Auto", "Consumer Cyclical", "Vehicle", "Motor"),
}

FALLBACK_NSE_UNIVERSE = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "BHARTIARTL", "ITC",
    "SBIN", "LT", "SUNPHARMA", "NTPC", "M&M", "AXISBANK", "KOTAKBANK", "HAL",
    "TITAN", "BAJFINANCE", "ULTRACEMCO", "MARUTI", "HCLTECH", "WIPRO", "POWERGRID",
    "ADANIENT", "ADANIPORTS", "ASIANPAINT", "TATASTEEL", "COALINDIA", "JSWSTEEL",
    "ONGC", "DRREDDY", "CIPLA", "DIVISLAB", "EICHERMOT", "TRENT", "BEL",
    "INDIGO", "BAJAJFINSV", "TECHM", "HINDUNILVR", "GRASIM", "TATAMOTORS",
    "NESTLEIND", "SBILIFE", "HDFCLIFE", "BPCL", "HEROMOTOCO", "APOLLOHOSP",
    "TATACONSUM", "JIOFIN", "SHRIRAMFIN",
]


# ==============================================================================
# 1. FULL UNIVERSE LOADER (NSE + BSE)
# ==============================================================================
def fetch_nse_symbols() -> List[Dict[str, str]]:
    """Downloads official NSE EQUITY_L.csv (all active EQ-series equities)."""
    url = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
        ),
        "Accept": "text/csv,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Referer": "https://www.nseindia.com/",
    }
    try:
        session = requests.Session()
        session.headers.update(headers)
        # Prime cookies softly, then fetch CSV
        try:
            session.get("https://www.nseindia.com", timeout=10)
        except Exception:
            pass
        resp = session.get(url, timeout=20)
        resp.raise_for_status()
        df = pd.read_csv(io.BytesIO(resp.content))
        df.columns = [c.strip().upper() for c in df.columns]
        if "SERIES" in df.columns:
            df = df[df["SERIES"].astype(str).str.strip().isin(["EQ", "BE"])]
        rows = []
        for _, r in df.iterrows():
            sym = str(r.get("SYMBOL", "")).strip()
            name = str(r.get("NAME OF COMPANY", sym)).strip()
            if sym and sym.isascii():
                rows.append({
                    "ticker": sym,
                    "yf_symbol": f"{sym}.NS",
                    "name": name,
                    "exchange": "NSE",
                })
        print(f"[Universe] Loaded {len(rows)} NSE equities from EQUITY_L.csv")
        return rows
    except Exception as exc:
        print(f"[Universe] NSE CSV download failed ({exc}); using fallback seed.")
        return [
            {"ticker": s, "yf_symbol": f"{s}.NS", "name": s, "exchange": "NSE"}
            for s in FALLBACK_NSE_UNIVERSE
        ]


def fetch_bse_exclusive_symbols(nse_names_norm: set) -> List[Dict[str, str]]:
    """
    Adds BSE-only active equities so total coverage spans ~5,000+ companies.
    Uses optional local `bse_equity.csv` if present, otherwise tries `bsedata`.
    """
    if not CONFIG["use_bse_exclusive"]:
        return []

    def norm_name(s: str) -> str:
        s = str(s).lower()
        for token in ("limited", "ltd.", "ltd", "india", "the", ".", ",", "&", "-"):
            s = s.replace(token, " ")
        return " ".join(s.split())

    rows: List[Dict[str, str]] = []
    csv_path = CONFIG["bse_csv_fallback"]

    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            df.columns = [c.strip() for c in df.columns]
            id_col = next((c for c in df.columns if "security id" in c.lower() or "symbol" in c.lower()), None)
            code_col = next((c for c in df.columns if "security code" in c.lower() or "scrip" in c.lower()), None)
            name_col = next((c for c in df.columns if "issuer" in c.lower() or "name" in c.lower()), None)
            for _, r in df.iterrows():
                name = str(r.get(name_col, "")).strip() if name_col else ""
                sec_id = str(r.get(id_col, "")).strip() if id_col else ""
                code = str(r.get(code_col, "")).strip() if code_col else ""
                if not name or norm_name(name) in nse_names_norm:
                    continue
                yf_sym = f"{sec_id}.BO" if sec_id and sec_id != "nan" else (f"{code}.BO" if code else "")
                if yf_sym:
                    rows.append({
                        "ticker": sec_id if sec_id and sec_id != "nan" else code,
                        "yf_symbol": yf_sym,
                        "name": name,
                        "exchange": "BSE",
                    })
            print(f"[Universe] Loaded {len(rows)} BSE-exclusive equities from {csv_path}")
            return rows
        except Exception as exc:
            print(f"[Universe] Failed reading {csv_path}: {exc}")

    # Automatic fallback via bsedata scrip code map
    try:
        from bsedata.bse import BSE  # type: ignore

        bse = BSE(update_codes=True)
        codes: Dict[str, str] = bse.getScripCodes()
        for scrip_code, company_name in codes.items():
            if not scrip_code or not company_name:
                continue
            if norm_name(company_name) in nse_names_norm:
                continue
            # Skip obvious debt/ETF/bond entries
            upper_name = company_name.upper()
            if any(k in upper_name for k in ("BOND", "NCD", "DEBENTURE", "G-SEC", "TBILL", "SDL")):
                continue
            rows.append({
                "ticker": str(scrip_code).strip(),
                "yf_symbol": f"{str(scrip_code).strip()}.BO",
                "name": str(company_name).strip(),
                "exchange": "BSE",
            })
        print(f"[Universe] Loaded {len(rows)} BSE-exclusive equities via bsedata")
    except Exception as exc:
        print(f"[Universe] BSE list unavailable ({exc}); continuing with NSE only.")
    return rows


# ==============================================================================
# 2. MACRO CONTEXT (GLOBAL + INDIA CUES)
# ==============================================================================
def fetch_macro_snapshot() -> Dict[str, float]:
    """Pulls live overnight US cues, FX, oil, and Nifty 50 change."""
    tickers = {
        "nifty_chg": "^NSEI",
        "sp500_chg": "^GSPC",
        "nasdaq_chg": "^IXIC",
        "usdinr": "INR=X",
        "brent": "BZ=F",
        "us10y": "^TNX",
    }
    snap: Dict[str, float] = {
        "nifty_chg": 0.0,
        "sp500_chg": 0.0,
        "nasdaq_chg": 0.0,
        "usdinr": 86.0,
        "usdinr_chg": 0.0,
        "brent": 75.0,
        "us10y": 4.5,
    }
    try:
        raw = yf.download(
            list(tickers.values()), period="5d", interval="1d",
            group_by="ticker", progress=False, threads=True, auto_adjust=False
        )
        for key, sym in tickers.items():
            try:
                sub = raw[sym]["Close"].dropna()
                if len(sub) >= 2:
                    last, prev = float(sub.iloc[-1]), float(sub.iloc[-2])
                    pct = ((last - prev) / prev) * 100.0 if prev > 0 else 0.0
                    if key in ("usdinr", "brent", "us10y"):
                        snap[key] = round(last, 2)
                        if key == "usdinr":
                            snap["usdinr_chg"] = round(pct, 2)
                    else:
                        snap[key] = round(pct, 2)
            except Exception:
                continue
    except Exception as exc:
        print(f"[Macro] Warning: macro fetch partial ({exc})")
    print(f"[Macro] Snapshot: {snap}")
    return snap


# ==============================================================================
# 3. STAGE 1 — FAST VECTORIZED TECHNICAL PRE-SCREEN (ALL 5,000+ TICKERS)
# ==============================================================================
def compute_rsi(closes: pd.Series, period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    delta = closes.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    last_gain, last_loss = float(gain.iloc[-1]), float(loss.iloc[-1])
    if last_loss == 0:
        return 100.0
    rs = last_gain / last_loss
    return 100.0 - (100.0 / (1.0 + rs))


def clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


def extract_ticker_df(batch_df: pd.DataFrame, sym: str, single: bool) -> Optional[pd.DataFrame]:
    try:
        if single:
            sub = batch_df.copy()
        else:
            if not isinstance(batch_df.columns, pd.MultiIndex):
                return None
            if sym in batch_df.columns.get_level_values(0):
                sub = batch_df[sym].copy()
            elif sym in batch_df.columns.get_level_values(1):
                sub = batch_df.xs(sym, axis=1, level=1).copy()
            else:
                return None
        if sub is None or sub.empty or "Close" not in sub.columns:
            return None
        return sub.dropna(subset=["Close", "High", "Low", "Volume"])
    except Exception:
        return None


def score_technical_row(meta: Dict[str, str], df: pd.DataFrame) -> Optional[Dict]:
    if len(df) < CONFIG["min_history_days"]:
        return None

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    vol = df["Volume"].astype(float)

    ltp = float(close.iloc[-1])
    prev = float(close.iloc[-2]) if len(close) >= 2 else ltp
    if not (math.isfinite(ltp) and ltp >= CONFIG["min_price_inr"] and prev > 0):
        return None

    avg_vol_20 = float(vol.iloc[-21:-1].mean()) if len(vol) >= 21 else float(vol.mean())
    last_vol = float(vol.iloc[-1])
    avg_turnover_cr = (avg_vol_20 * ltp) / 1e7
    if avg_turnover_cr < CONFIG["min_avg_turnover_cr"]:
        return None

    ret_1d = ((ltp - prev) / prev) * 100.0
    ret_5d = ((ltp - float(close.iloc[-6])) / float(close.iloc[-6])) * 100.0 if len(close) >= 6 else ret_1d
    ret_20d = ((ltp - float(close.iloc[-21])) / float(close.iloc[-21])) * 100.0 if len(close) >= 21 else ret_5d

    vol_ratio = last_vol / avg_vol_20 if avg_vol_20 > 0 else 1.0
    day_high, day_low = float(high.iloc[-1]), float(low.iloc[-1])
    close_strength = (ltp - day_low) / (day_high - day_low) if (day_high - day_low) > 0 else 0.5

    sma20 = float(close.iloc[-20:].mean())
    sma50 = float(close.iloc[-50:].mean()) if len(close) >= 50 else sma20
    rsi = compute_rsi(close, 14)

    # Filter out extreme overbought blow-offs and deep falling knives
    if rsi > CONFIG["max_rsi_blowoff"] or ret_1d < -3.0:
        return None

    # Normalized sub-scores (0–100)
    s_1d = clamp(50.0 + ret_1d * 8.0)
    s_5d = clamp(50.0 + ret_5d * 4.5)
    s_20d = clamp(50.0 + ret_20d * 2.2)
    s_vol = clamp((vol_ratio - 0.6) * 42.0)
    s_cls = clamp(close_strength * 100.0)
    s_sma = clamp(50.0 + ((ltp / sma20 - 1.0) * 300.0) + ((sma20 / sma50 - 1.0) * 200.0))
    # Sweet-spot RSI between 52 and 70 scores highest
    if 52.0 <= rsi <= 70.0:
        s_rsi = 90.0 - abs(rsi - 61.0) * 1.5
    elif rsi < 52.0:
        s_rsi = clamp(40.0 + (rsi - 30.0) * 2.0)
    else:
        s_rsi = clamp(80.0 - (rsi - 70.0) * 4.5)

    tech_score = (
        s_1d * TECH_WEIGHTS["mom_1d"]
        + s_5d * TECH_WEIGHTS["mom_5d"]
        + s_20d * TECH_WEIGHTS["mom_20d"]
        + s_vol * TECH_WEIGHTS["vol_surge"]
        + s_cls * TECH_WEIGHTS["close_strength"]
        + s_sma * TECH_WEIGHTS["trend_sma"]
        + s_rsi * TECH_WEIGHTS["rsi_quality"]
    )

    support = float(min(day_low, low.iloc[-5:].min()))
    resistance = float(high.iloc[-60:].max() if len(high) >= 60 else high.max())

    return {
        **meta,
        "ltp": round(ltp, 2),
        "chg": round(ret_1d, 2),
        "ret_5d": round(ret_5d, 2),
        "ret_20d": round(ret_20d, 2),
        "vol_ratio": round(vol_ratio, 2),
        "avg_turnover_cr": round(avg_turnover_cr, 2),
        "close_strength": round(close_strength, 2),
        "rsi": round(rsi, 1),
        "sma20": round(sma20, 2),
        "sma50": round(sma50, 2),
        "support": round(support, 2),
        "resistance": round(resistance, 2),
        "tech_score": round(tech_score, 2),
    }


def run_stage1_scan(universe: List[Dict[str, str]]) -> Tuple[List[Dict], int]:
    """Scans the entire NSE + BSE universe in fast batched downloads."""
    batch_size = CONFIG["batch_size"]
    candidates: List[Dict] = []
    liquid_count = 0
    total = len(universe)

    for start in range(0, total, batch_size):
        chunk = universe[start : start + batch_size]
        syms = [c["yf_symbol"] for c in chunk]
        batch_num = start // batch_size + 1
        total_batches = math.ceil(total / batch_size)
        print(f"[Stage 1] Batch {batch_num}/{total_batches} ({len(syms)} tickers)...")
        try:
            data = yf.download(
                syms,
                period="3mo",
                interval="1d",
                group_by="ticker",
                threads=True,
                progress=False,
                auto_adjust=False,
            )
        except Exception as exc:
            print(f"[Stage 1] Batch {batch_num} failed: {exc}")
            continue

        single = len(syms) == 1
        for meta in chunk:
            df = extract_ticker_df(data, meta["yf_symbol"], single)
            if df is None:
                continue
            scored = score_technical_row(meta, df)
            if scored is not None:
                liquid_count += 1
                candidates.append(scored)

        time.sleep(CONFIG["batch_pause_sec"])

    candidates.sort(key=lambda x: x["tech_score"], reverse=True)
    print(f"[Stage 1] Liquid stocks passing filter: {liquid_count} / {total}")
    return candidates[: CONFIG["top_finalists"]], liquid_count


# ==============================================================================
# 4. STAGE 2 — DEEP FUNDAMENTAL + NEWS ANALYST PASS (TOP 25 FINALISTS)
# ==============================================================================
def macro_sector_score(sector: str, macro: Dict[str, float]) -> Tuple[float, List[str]]:
    sec_up = sector.lower()
    score = 55.0
    notes: List[str] = []

    if any(k.lower() in sec_up for k in SECTOR_MACRO_KEYWORDS["IT"]):
        if macro.get("nasdaq_chg", 0) > 0:
            score += 18
            notes.append(f"Nasdaq closed +{macro['nasdaq_chg']:.2f}%, supporting Indian IT sentiment")
        if macro.get("usdinr_chg", 0) > 0.15:
            score += 12
            notes.append(f"Weaker rupee (₹{macro['usdinr']:.2f}/USD) boosts export margins")
    elif any(k.lower() in sec_up for k in SECTOR_MACRO_KEYWORDS["PHARMA"]):
        score += 10
        notes.append("Defensive healthcare demand with natural USD revenue hedge")
        if macro.get("usdinr_chg", 0) > 0.15:
            score += 10
    elif any(k.lower() in sec_up for k in SECTOR_MACRO_KEYWORDS["BANK"]):
        if macro.get("nifty_chg", 0) >= 0:
            score += 14
            notes.append("Healthy index breadth supports large-cap financials")
    elif any(k.lower() in sec_up for k in SECTOR_MACRO_KEYWORDS["POWER"]):
        score += 10
        notes.append("Regulated utility cash flows cushion global rate volatility")
    elif any(k.lower() in sec_up for k in SECTOR_MACRO_KEYWORDS["AUTO"]):
        if macro.get("brent", 80) < 85:
            score += 10
            notes.append(f"Manageable Brent crude (${macro['brent']:.1f}/bbl) supports auto margins")

    return clamp(score), notes


def parse_news(raw_news: List[dict]) -> List[Dict[str, str]]:
    items = []
    for entry in (raw_news or [])[:4]:
        # Handle both legacy and newer yfinance news schemas
        content = entry.get("content", {}) if isinstance(entry.get("content"), dict) else {}
        title = entry.get("title") or content.get("title") or ""
        publisher = entry.get("publisher") or (content.get("provider") or {}).get("displayName") or "Market News"
        link = (
            entry.get("link")
            or (content.get("canonicalUrl") or {}).get("url")
            or (content.get("clickThroughUrl") or {}).get("url")
            or ""
        )
        if title:
            items.append({
                "title": str(title).strip()[:160],
                "publisher": str(publisher).strip()[:40],
                "url": str(link).strip(),
            })
    return items[:3]


def enrich_and_rank_finalists(finalists: List[Dict], macro: Dict[str, float]) -> List[Dict]:
    enriched: List[Dict] = []
    for item in finalists:
        sym = item["yf_symbol"]
        try:
            tk = yf.Ticker(sym)
            info = tk.info or {}
            news = parse_news(getattr(tk, "news", []) or [])
        except Exception:
            info, news = {}, []

        sector = str(info.get("sector") or info.get("industry") or "Indian Equities").strip()
        long_name = str(info.get("shortName") or info.get("longName") or item["name"]).strip()
        pe = info.get("trailingPE")
        pe_val = float(pe) if isinstance(pe, (int, float)) and pe > 0 else None
        eps = info.get("trailingEps")
        eps_val = round(float(eps), 2) if isinstance(eps, (int, float)) else None
        div_raw = info.get("dividendYield")
        # yfinance returns fraction (0.029) or percentage depending on version
        if isinstance(div_raw, (int, float)) and div_raw >= 0:
            div_pct = float(div_raw) * 100.0 if div_raw < 0.25 else float(div_raw)
        else:
            div_pct = 0.0
        mcap = info.get("marketCap")
        mcap_cr = round(float(mcap) / 1e7, 0) if isinstance(mcap, (int, float)) and mcap > 0 else None
        high_52 = info.get("fiftyTwoWeekHigh")
        low_52 = info.get("fiftyTwoWeekLow")
        debt_to_eq = info.get("debtToEquity")

        # Valuation sub-score
        if pe_val is None:
            val_score = 48.0
        elif pe_val <= 15:
            val_score = 92.0
        elif pe_val <= 25:
            val_score = 78.0
        elif pe_val <= 40:
            val_score = 58.0
        else:
            val_score = 38.0

        div_score = clamp(div_pct * 22.0 + 25.0)
        macro_score, macro_notes = macro_sector_score(sector, macro)

        final_score = (
            item["tech_score"] * FINAL_WEIGHTS["tech_score"]
            + val_score * FINAL_WEIGHTS["valuation"]
            + div_score * FINAL_WEIGHTS["dividend"]
            + macro_score * FINAL_WEIGHTS["macro_fit"]
        )

        # Build concise analyst thesis & risk list
        bull_points: List[str] = []
        if item["chg"] >= 0.8:
            bull_points.append(f"Closed +{item['chg']:.2f}% with {item['close_strength']*100:.0f}% intraday range strength (buyers held into close).")
        if item["vol_ratio"] >= 1.3:
            bull_points.append(f"Volume surged {item['vol_ratio']:.2f}x above its 20-day average (₹{item['avg_turnover_cr']:.1f} Cr/day avg turnover).")
        if item["ltp"] > item["sma20"] >= item["sma50"]:
            bull_points.append(f"Trading above both SMA20 (₹{item['sma20']:,.1f}) and SMA50 (₹{item['sma50']:,.1f}), confirming uptrend.")
        if pe_val and pe_val <= 22:
            bull_points.append(f"Reasonable valuation at {pe_val:.1f}x trailing P/E" + (f" with {div_pct:.2f}% dividend yield." if div_pct >= 1 else "."))
        elif div_pct >= 2.0:
            bull_points.append(f"Strong {div_pct:.2f}% dividend yield cushions downside.")
        bull_points.extend(macro_notes[:1])
        if news:
            bull_points.append(f"Active news flow: {news[0]['title']}")

        risks: List[str] = []
        if pe_val and pe_val >= 40:
            risks.append(f"Elevated {pe_val:.1f}x P/E leaves little margin for earnings disappointment.")
        if item["rsi"] >= 68:
            risks.append(f"RSI at {item['rsi']:.1f} is nearing short-term overbought territory; watch for morning pullback.")
        if item["avg_turnover_cr"] < 15:
            risks.append(f"Moderate liquidity (₹{item['avg_turnover_cr']:.1f} Cr/day avg); use limit orders, not market orders.")
        if isinstance(debt_to_eq, (int, float)) and debt_to_eq > 120:
            risks.append(f"Higher leverage (Debt/Equity ~{debt_to_eq:.0f}%), sensitive to elevated interest rates.")
        if not risks:
            risks.append("Overnight global cues or opening gap-ups can alter intraday risk-reward quickly.")

        # Category tags matching clean frontend filters
        cats: List[str] = []
        if item["chg"] >= 0.7 or item["vol_ratio"] >= 1.3 or item["ret_5d"] >= 2.5:
            cats.append("Momentum")
        if (pe_val is not None and pe_val <= 22) or div_pct >= 2.0:
            cats.append("Value")
        if any(k.lower() in sector.lower() for k in ("tech", "software", "health", "pharma")):
            cats.append("Exporter")
        if not cats:
            cats.append("Momentum")

        tag = (
            "Breakout Setup" if item["vol_ratio"] >= 1.6 and item["chg"] >= 1.0
            else "Strong Buy Setup" if final_score >= 76
            else "Value Pick" if "Value" in cats and (pe_val or 99) <= 18
            else "Momentum Pick"
        )

        # Short summary headline shown on collapsed card
        summary_reason = bull_points[0] if bull_points else f"Ranked top in 5,000+ screen with score {final_score:.0f}/100."

        enriched.append({
            "ticker": item["ticker"],
            "exchange": item["exchange"],
            "name": long_name,
            "sector": sector,
            "tag": tag,
            "cat": cats,
            "score": int(round(final_score)),
            "ltp": item["ltp"],
            "chg": item["chg"],
            "ret_5d": item["ret_5d"],
            "vol_ratio": item["vol_ratio"],
            "turnover_cr": item["avg_turnover_cr"],
            "rsi": item["rsi"],
            "pe": round(pe_val, 1) if pe_val else 0.0,
            "eps": eps_val,
            "div": round(div_pct, 2),
            "mcap_cr": mcap_cr,
            "support": item["support"],
            "resistance": round(float(high_52), 2) if isinstance(high_52, (int, float)) and high_52 > item["ltp"] else item["resistance"],
            "high_52": round(float(high_52), 2) if isinstance(high_52, (int, float)) else None,
            "low_52": round(float(low_52), 2) if isinstance(low_52, (int, float)) else None,
            "reason": summary_reason,
            "thesis": bull_points[:4],
            "risks": risks[:3],
            "news": news,
        })

    enriched.sort(key=lambda x: x["score"], reverse=True)
    for idx, row in enumerate(enriched[: CONFIG["output_picks"]], start=1):
        row["rank"] = idx
    return enriched[: CONFIG["output_picks"]]


def next_trading_day_label(now_ist: datetime) -> str:
    d = now_ist.date() + timedelta(days=1)
    while d.weekday() >= 5:  # Skip Sat/Sun
        d += timedelta(days=1)
    return d.strftime("%a, %d %b %Y")


def main() -> None:
    started = time.time()
    now_ist = datetime.now(IST)
    print(f"=== IndiaPulse Full-Market Scan started at {now_ist.strftime('%Y-%m-%d %H:%M:%S IST')} ===")

    nse_list = fetch_nse_symbols()
    nse_names = {
        " ".join(
            s["name"].lower().replace("limited", "").replace("ltd.", "").replace("ltd", "").split()
        )
        for s in nse_list
    }
    bse_only = fetch_bse_exclusive_symbols(nse_names)
    full_universe = nse_list + bse_only
    print(f"[Universe] Total combined NSE + BSE unique tickers: {len(full_universe)}")

    macro = fetch_macro_snapshot()
    finalists, liquid_count = run_stage1_scan(full_universe)
    picks = enrich_and_rank_finalists(finalists, macro)

    payload = {
        "updated_at": now_ist.strftime("%d %b %Y, %H:%M IST"),
        "next_session": next_trading_day_label(now_ist),
        "stats": {
            "nse_count": len(nse_list),
            "bse_exclusive_count": len(bse_only),
            "total_scanned": len(full_universe),
            "liquid_passed": liquid_count,
            "deep_analyzed": len(finalists),
            "final_picks": len(picks),
            "runtime_sec": round(time.time() - started, 1),
        },
        "macro": macro,
        "picks": picks,
    }

    with open(CONFIG["output_path"], "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"=== Done in {payload['stats']['runtime_sec']}s -> wrote {len(picks)} top picks to {CONFIG['output_path']} ===")


if __name__ == "__main__":
    main()
