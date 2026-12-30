#!/usr/bin/env python3
"""
IndiaPulse Quant — Private Backend Scanner & Options Desk Generator (v3)
------------------------------------------------------------------------
Upgrades in v3:
1. Full NSE+BSE 5000+ Stage 1 funnel with 120-stock liquid NSE fallback.
2. Signed volume accumulation + falling-knife filter (-2.0%).
3. Anti-chase filter: penalizes 1-day spikes > +5% (and caps > +9%) and
   extended surges closing within 2% of 52-week highs.
4. Buffett Quality + Margin-of-Safety Stage 2 scoring with HARD P/E ceiling
   (steep penalties above 40x / 55x / 80x P/E).
5. Separate buckets: `large_cap_core` and `mid_small_momentum` alongside `picks`.
6. Live `options` object in data.json for NIFTY 50, BANK NIFTY, and India VIX
   with 14-day ATR-buffered ranges, dynamic debit spreads, and trend-adaptive
   credit spreads (Bull Put above SMA20 / Bear Call below SMA20).

Preserves the full existing data.json schema so index.html stays compatible.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration (kept private inside update_data.py)
# ---------------------------------------------------------------------------
OUTPUT_PATH = Path("data.json")
MIN_PRICE = 25.0
MIN_AVG_TURNOVER_CR = 2.0  # INR crore/day
FALLING_KNIFE_PCT = -2.0   # hard exclude below -2.0% 1D
STAGE1_FINALISTS = 40
FINAL_PICKS_COUNT = 10
BATCH_SIZE = 120
LARGE_CAP_THRESHOLD_CR = 20000.0  # ₹20,000 Cr+ -> Large-Cap Core bucket

# Stage 2 Buffett Quality + Margin-of-Safety Weights (sum = 1.00)
STAGE2_WEIGHTS = {
    "moat_profitability": 0.25,
    "balance_sheet": 0.15,
    "cashflow_growth": 0.15,
    "margin_of_safety": 0.20,
    "dividend": 0.05,
    "directional_accum": 0.15,
    "macro_fit": 0.05,
}

# Fallback 120 liquid NSE symbols if NSE EQUITY_L.csv blocks cloud runner IP
FALLBACK_NSE_120 = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "BHARTIARTL", "INFY", "ITC", "SBIN",
    "LT", "HINDUNILVR", "BAJFINANCE", "HCLTECH", "MARUTI", "SUNPHARMA", "ADANIENT",
    "KOTAKBANK", "TITAN", "ONGC", "NTPC", "TATAMOTORS", "AXISBANK", "ADANIPORTS",
    "COALINDIA", "POWERGRID", "BAJAJFINSV", "WIPRO", "M&M", "ULTRACEMCO", "ASIANPAINT",
    "NESTLEIND", "TATASTEEL", "JSWSTEEL", "GRASIM", "TECHM", "HINDALCO", "INDUSINDBK",
    "CIPLA", "DRREDDY", "EICHERMOT", "DIVISLAB", "BRITANNIA", "APOLLOHOSP", "HEROMOTOCO",
    "TATACONSUM", "BPCL", "SBILIFE", "HDFCLIFE", "BAJAJ-AUTO", "SHRIRAMFIN", "TRENT",
    "BEL", "HAL", "VEDL", "ZOMATO", "JIOFIN", "DLF", "CHOLAFIN", "GAIL", "IOC", "PIDILITIND",
    "SIEMENS", "ABB", "INDIGO", "TVSMOTOR", "ADANIGREEN", "ADANIPOWER", "IRCTC", "IRFC",
    "PFC", "RECLTD", "BANKBARODA", "PNB", "CANBK", "UNIONBANK", "IDFCFIRSTB", "FEDERALBNK",
    "INDHOTEL", "LTIM", "PERSISTENT", "COFORGE", "KPITTECH", "POLYCAB", "HAVELLS", "VOLTAS",
    "PIIND", "UPL", "SRF", "AUROPHARMA", "LUPIN", "ZYDUSLIFE", "TORNTPHARM", "ALKEM",
    "DABUR", "MARICO", "GODREJCP", "COLPAL", "ICICIPRULI", "ICICIGI", "MUTHOOTFIN",
    "MOTHERSON", "BOSCHLTD", "BHARATFORG", "CUMMINSIND", "CGPOWER", "BHEL", "NHPC",
    "TATAPOWER", "JSWENERGY", "NAUKRI", "MAXHEALTH", "FORTIS", "BIOCON", "PETRONET",
    "IGL", "CONCOR", "ASTRAL", "DEEPAKNTR", "TATAELXSI", "OBEROIRLTY", "GODREJPROP",
]

OIL_SENSITIVE_KEYWORDS = ("bpcl", "hpcl", "hindpetro", "ioc", "indian oil", "asianpaint", "berger", "indigo", "interglobe", "tyre", "mrf", "apollo tyres")
FINANCIAL_KEYWORDS = ("bank", "finance", "finserv", "capital", "housing", "insurance", "life", "lending", "credit", "amc")


# ---------------------------------------------------------------------------
# Helper math & scoring functions (pure, easily unit-tested)
# ---------------------------------------------------------------------------
def clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, float(val)))


def safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def round_to_step(price: float, step: int) -> int:
    return int(round(price / step) * step)


def compute_rsi(close: pd.Series, period: int = 14) -> float:
    if len(close) < period + 2:
        return 50.0
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(period).mean()
    loss = (-delta.clip(upper=0.0)).rolling(period).mean()
    last_gain = safe_float(gain.iloc[-1], 0.0) or 0.0
    last_loss = safe_float(loss.iloc[-1], 0.0) or 0.0
    if last_loss == 0:
        return 75.0 if last_gain > 0 else 50.0
    rs = last_gain / last_loss
    return float(100.0 - (100.0 / (1.0 + rs)))


def compute_atr(df: pd.DataFrame, period: int = 14) -> float:
    if len(df) < period + 1:
        return float((df["High"] - df["Low"]).tail(max(1, len(df))).mean())
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return float(tr.rolling(period).mean().iloc[-1])


def anti_chase_penalty(ret_1d: float, dist_from_52w_high_pct: float) -> Tuple[float, List[str]]:
    """
    Penalizes exhausted single-day spikes and breakouts crammed right against 52W highs.
    Returns (penalty_points_to_subtract, human_readable_flags).
    """
    penalty = 0.0
    flags: List[str] = []

    if ret_1d > 9.0:
        penalty += 28.0
        flags.append(f"Extreme 1D spike ({ret_1d:+.1f}%) — high reversal risk")
    elif ret_1d > 5.0:
        penalty += 14.0 + (ret_1d - 5.0) * 2.5
        flags.append(f"Extended 1D move ({ret_1d:+.1f}%) — anti-chase penalty")

    if ret_1d > 3.5 and dist_from_52w_high_pct <= 2.0:
        penalty += 8.0
        flags.append("Near 52W high after surge")

    return penalty, flags


def pe_ceiling_penalty(pe: Optional[float]) -> Tuple[float, Optional[str]]:
    """
    Hard valuation discipline for the Buffett screen:
    steeply penalizes high-P/E stocks with thin margin of safety.
    """
    if pe is None or pe <= 0:
        return 6.0, "Missing or negative P/E"
    if pe > 80.0:
        return 28.0, f"Very steep P/E ({pe:.1f}x > 80x ceiling)"
    if pe > 55.0:
        return 22.0, f"High P/E ({pe:.1f}x > 55x)"
    if pe > 40.0:
        return 12.0, f"Elevated P/E ({pe:.1f}x > 40x)"
    return 0.0, None


def compute_signed_accum_score(ret_1d: float, vol_ratio: float, close_strength: float, rsi: float, above_sma20: bool, above_sma50: bool) -> float:
    """
    Directional accumulation score (0–100):
    Heavy volume on green days with strong closes boosts score.
    Heavy volume on red days (distribution) subtracts points.
    """
    score = 50.0
    if ret_1d > 0:
        # Reward healthy accumulation on green days, capping extreme spikes
        capped_vol = min(vol_ratio, 3.0)
        score += (capped_vol - 1.0) * 11.0 * (0.5 + 0.5 * close_strength)
        if 0.4 <= ret_1d <= 4.5:
            score += 8.0
    else:
        # Penalize distribution on red days (fixes the TATACONSUM bug)
        score -= max(0.0, (vol_ratio - 1.0)) * 12.0
        score -= abs(ret_1d) * 4.5

    # Intraday close position (0=closed at low, 1=closed at high)
    score += (close_strength - 0.5) * 18.0

    # Trend structure
    if above_sma20:
        score += 7.0
    if above_sma50:
        score += 5.0

    # RSI sweet spot (45–68)
    if 45.0 <= rsi <= 68.0:
        score += 8.0
    elif rsi > 75.0:
        score -= 10.0
    elif rsi < 38.0:
        score -= 6.0

    return clamp(score)


def is_financial_company(sector: str, industry: str, name: str) -> bool:
    blob = f"{sector} {industry} {name}".lower()
    return any(k in blob for k in FINANCIAL_KEYWORDS)


def is_oil_sensitive(sector: str, industry: str, name: str) -> bool:
    blob = f"{sector} {industry} {name}".lower()
    return any(k in blob for k in OIL_SENSITIVE_KEYWORDS)


def score_stage2_buffett(metrics: Dict[str, Any], macro: Dict[str, Any]) -> Dict[str, Any]:
    """
    Stage 2 Buffett Quality + Margin-of-Safety scoring (0–100).
    Returns dict with final `score`, component breakdown, and `flags`.
    """
    is_fin = bool(metrics.get("is_financial", False))
    name = str(metrics.get("name", ""))
    sector = str(metrics.get("sector", ""))
    industry = str(metrics.get("industry", ""))

    # 1. Moat & Profitability (25%)
    roe = safe_float(metrics.get("roe"))
    op_margin = safe_float(metrics.get("operating_margin"))
    net_margin = safe_float(metrics.get("profit_margin"))
    moat = 45.0
    if roe is not None:
        moat = clamp(30.0 + roe * 220.0) if roe >= 0 else 15.0
    if op_margin is not None:
        moat = 0.65 * moat + 0.35 * clamp(25.0 + op_margin * 240.0)
    if net_margin is not None:
        moat = 0.80 * moat + 0.20 * clamp(25.0 + net_margin * 280.0)

    # 2. Balance Sheet Fortress (15%)
    dte = safe_float(metrics.get("debt_to_equity"))
    curr_ratio = safe_float(metrics.get("current_ratio"))
    if is_fin:
        bs = 68.0  # D/E isn't meaningful for banks/NBFCs
    else:
        bs = 50.0
        if dte is not None:
            # yfinance debtToEquity is usually % (e.g. 45 = 0.45x)
            dte_ratio = dte / 100.0 if dte > 10 else dte
            if dte_ratio <= 0.35:
                bs += 28.0
            elif dte_ratio <= 0.75:
                bs += 14.0
            elif dte_ratio <= 1.2:
                bs -= 5.0
            else:
                bs -= 20.0
        if curr_ratio is not None:
            if curr_ratio >= 1.5:
                bs += 16.0
            elif curr_ratio >= 1.2:
                bs += 8.0
            elif curr_ratio < 1.0:
                bs -= 12.0
    bs = clamp(bs)

    # 3. Cash Flow & Growth (15%)
    fcf = safe_float(metrics.get("free_cashflow"))
    mcap = safe_float(metrics.get("market_cap"))
    earn_g = safe_float(metrics.get("earnings_growth"))
    rev_g = safe_float(metrics.get("revenue_growth"))
    cfg = 48.0
    if fcf is not None and mcap and mcap > 0:
        fcf_yield = fcf / mcap
        cfg += clamp(fcf_yield * 500.0, -15.0, 28.0)
    if earn_g is not None:
        cfg += clamp(earn_g * 90.0, -18.0, 22.0)
    if rev_g is not None:
        cfg += clamp(rev_g * 60.0, -12.0, 14.0)
    cfg = clamp(cfg)

    # 4. Margin of Safety / Valuation (20%)
    trailing_pe = safe_float(metrics.get("trailing_pe"))
    forward_pe = safe_float(metrics.get("forward_pe"))
    pe_used = forward_pe if (forward_pe and 0 < forward_pe < 200) else trailing_pe
    pb = safe_float(metrics.get("price_to_book"))
    dist_52h = safe_float(metrics.get("dist_from_52w_high_pct"), 10.0) or 10.0

    mos = 50.0
    if pe_used is not None and pe_used > 0:
        if pe_used <= 16:
            mos = 90.0
        elif pe_used <= 24:
            mos = 76.0
        elif pe_used <= 32:
            mos = 62.0
        elif pe_used <= 40:
            mos = 46.0
        elif pe_used <= 55:
            mos = 28.0
        else:
            mos = 12.0
    if pb is not None and pb > 0 and not is_fin:
        if pb <= 3.0:
            mos += 8.0
        elif pb > 8.0:
            mos -= 10.0
    # Slight bonus for quality pullback (5–22% below 52W high)
    if 5.0 <= dist_52h <= 22.0:
        mos += 7.0
    mos = clamp(mos)

    # 5. Dividend & Shareholder Return (5%)
    div_yield_pct = safe_float(metrics.get("dividend_yield_pct"), 0.0) or 0.0
    div_score = clamp(25.0 + div_yield_pct * 16.0)

    # 6. Directional Accumulation (15%)
    accum = safe_float(metrics.get("accum_score"), 50.0) or 50.0

    # 7. Macro Fit (5%)
    brent = safe_float(macro.get("brent"), 85.0) or 85.0
    macro_score = 55.0
    flags: List[str] = []
    if is_oil_sensitive(sector, industry, name):
        if brent >= 90.0:
            macro_score = 15.0
            flags.append(f"Crude headwind (Brent ${brent:.2f}/bbl)")
        elif brent >= 88.0:
            macro_score = 30.0
            flags.append(f"Elevated crude sensitivity (${brent:.2f}/bbl)")
        elif brent <= 80.0:
            macro_score = 80.0

    raw_score = (
        moat * STAGE2_WEIGHTS["moat_profitability"]
        + bs * STAGE2_WEIGHTS["balance_sheet"]
        + cfg * STAGE2_WEIGHTS["cashflow_growth"]
        + mos * STAGE2_WEIGHTS["margin_of_safety"]
        + div_score * STAGE2_WEIGHTS["dividend"]
        + accum * STAGE2_WEIGHTS["directional_accum"]
        + macro_score * STAGE2_WEIGHTS["macro_fit"]
    )

    # Hard P/E Ceiling & Anti-Chase Adjustments
    pe_pen, pe_flag = pe_ceiling_penalty(trailing_pe or pe_used)
    chase_pen, chase_flags = anti_chase_penalty(float(metrics.get("ret_1d", 0.0)), dist_52h)
    if pe_flag:
        flags.append(pe_flag)
    flags.extend(chase_flags)

    final_score = clamp(raw_score - pe_pen - chase_pen)
    return {
        "score": round(final_score, 1),
        "raw_score": round(raw_score, 1),
        "pe_penalty": round(pe_pen, 1),
        "anti_chase_penalty": round(chase_pen, 1),
        "flags": flags,
        "components": {
            "moat": round(moat, 1),
            "balance_sheet": round(bs, 1),
            "cashflow_growth": round(cfg, 1),
            "margin_of_safety": round(mos, 1),
            "dividend": round(div_score, 1),
            "accum": round(accum, 1),
            "macro": round(macro_score, 1),
        },
    }


# ---------------------------------------------------------------------------
# Dynamic Options Desk Builder (Nifty 50, Bank Nifty, India VIX + ATR)
# ---------------------------------------------------------------------------
def build_index_options_plan(
    name: str,
    symbol: str,
    df: pd.DataFrame,
    vix: float,
    step: int,
    spread_width: int,
) -> Dict[str, Any]:
    """
    Computes ATR-buffered Options Desk playbook for an index:
    - 1D implied move = close * (vix/100) / sqrt(252)
    - ATR-buffered intraday band = max(implied_1d, 1.25 * ATR14)
    - Trend-adaptive credit spread:
        * Above SMA20 -> Bull Put Credit Spread (short strike outside prior low & 1.25*ATR)
        * Below SMA20 -> Bear Call Credit Spread (short strike outside prior high & 1.25*ATR)
    """
    close = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2]) if len(df) >= 2 else close
    high = float(df["High"].iloc[-1])
    low = float(df["Low"].iloc[-1])
    chg_pct = ((close / prev_close) - 1.0) * 100.0 if prev_close else 0.0

    atr_14 = compute_atr(df, 14)
    sma_20 = float(df["Close"].rolling(min(20, len(df))).mean().iloc[-1])
    ret_5d_pct = ((close / float(df["Close"].iloc[-6])) - 1.0) * 100.0 if len(df) >= 6 else chg_pct
    trend_bias = "Bullish / Neutral" if close >= sma_20 else "Cautious / Bearish"

    implied_1d_pts = close * (max(vix, 8.0) / 100.0) / math.sqrt(252.0)
    atr_buffer_pts = max(implied_1d_pts, 1.25 * atr_14)

    atm = round_to_step(close, step)
    call_trigger = round_to_step(max(close + 0.15 * atr_14, close + (step * 0.4)), step)
    put_trigger = round_to_step(min(close - 0.15 * atr_14, close - (step * 0.4)), step)

    # Debit spreads (15-min breakout confirmation)
    call_buy = atm
    call_sell = atm + spread_width
    put_buy = atm
    put_sell = atm - spread_width

    # Trend-adaptive high-PoP credit spread (~0.15–0.18 Delta style buffer)
    if close >= sma_20:
        short_pe = round_to_step(min(low, close - atr_buffer_pts), step)
        long_pe = short_pe - spread_width
        credit_spread = {
            "type": "Bull Put Credit Spread",
            "bias": "Income (Above Support)",
            "condition": f"Stay above {short_pe:,}",
            "legs": f"Sell {short_pe:,} PE + Buy {long_pe:,} PE",
            "short_strike": short_pe,
            "long_strike": long_pe,
        }
    else:
        short_ce = round_to_step(max(high, close + atr_buffer_pts), step)
        long_ce = short_ce + spread_width
        credit_spread = {
            "type": "Bear Call Credit Spread",
            "bias": "Income (Below Resistance)",
            "condition": f"Stay below {short_ce:,}",
            "legs": f"Sell {short_ce:,} CE + Buy {long_ce:,} CE",
            "short_strike": short_ce,
            "long_strike": long_ce,
        }

    return {
        "name": name,
        "symbol": symbol,
        "close": round(close, 2),
        "change_pct": round(chg_pct, 2),
        "day_high": round(high, 2),
        "day_low": round(low, 2),
        "sma_20": round(sma_20, 2),
        "atr_14": round(atr_14, 2),
        "ret_5d_pct": round(ret_5d_pct, 2),
        "trend_bias": trend_bias,
        "implied_1d_pts": round(implied_1d_pts),
        "implied_range": [round(close - implied_1d_pts), round(close + implied_1d_pts)],
        "atr_buffer_pts": round(atr_buffer_pts),
        "buffered_range": [round(close - atr_buffer_pts), round(close + atr_buffer_pts)],
        "no_trade_zone": [put_trigger, call_trigger],
        "call_setup": {
            "trigger": f"15-min close > {call_trigger:,}",
            "trigger_level": call_trigger,
            "legs": f"Buy {call_buy:,} CE + Sell {call_sell:,} CE",
        },
        "put_setup": {
            "trigger": f"15-min close < {put_trigger:,}",
            "trigger_level": put_trigger,
            "legs": f"Buy {put_buy:,} PE + Sell {put_sell:,} PE",
        },
        "credit_spread": credit_spread,
    }


def fetch_macro_and_options() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    macro = {"brent": 85.0, "usdinr": 93.5, "nifty_close": None, "nifty_1d_pct": None, "regime": "Neutral"}
    options: Dict[str, Any] = {
        "updated_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST"),
        "india_vix": 13.0,
        "vix_change_pct": 0.0,
        "vix_regime": "Normal IV",
        "execution_windows": "9:30–11:00 AM & 1:30–2:45 PM IST (15-min candle close confirmation)",
        "risk_rules": "Max 1–2% risk per trade; never average down losing options; avoid first 15 min.",
        "indices": {},
    }

    try:
        brent_hist = yf.Ticker("BZ=F").history(period="5d")
        if not brent_hist.empty:
            macro["brent"] = round(float(brent_hist["Close"].iloc[-1]), 2)
    except Exception:
        pass

    try:
        inr_hist = yf.Ticker("INR=X").history(period="5d")
        if not inr_hist.empty:
            macro["usdinr"] = round(float(inr_hist["Close"].iloc[-1]), 2)
    except Exception:
        pass

    try:
        vix_hist = yf.Ticker("^INDIAVIX").history(period="1mo")
        if not vix_hist.empty:
            vix_close = float(vix_hist["Close"].iloc[-1])
            vix_prev = float(vix_hist["Close"].iloc[-2]) if len(vix_hist) >= 2 else vix_close
            options["india_vix"] = round(vix_close, 2)
            options["vix_change_pct"] = round(((vix_close / vix_prev) - 1.0) * 100.0, 2) if vix_prev else 0.0
            if vix_close < 13.5:
                options["vix_regime"] = "Low IV (prefer debit spreads / ATR-buffered credit)"
            elif vix_close > 18.0:
                options["vix_regime"] = "Elevated IV (prefer defined-risk credit spreads)"
            else:
                options["vix_regime"] = "Moderate IV (balanced spread regime)"
    except Exception:
        pass

    vix_val = float(options["india_vix"])

    for key, label, yf_sym, step, width in [
        ("nifty50", "NIFTY 50", "^NSEI", 50, 150),
        ("banknifty", "BANK NIFTY", "^NSEBANK", 100, 400),
    ]:
        try:
            df = yf.Ticker(yf_sym).history(period="3mo")
            if df is not None and len(df) >= 5:
                plan = build_index_options_plan(label, yf_sym, df, vix_val, step, width)
                options["indices"][key] = plan
                if key == "nifty50":
                    macro["nifty_close"] = plan["close"]
                    macro["nifty_1d_pct"] = plan["change_pct"]
                    macro["regime"] = "Risk-Off" if plan["close"] < plan["sma_20"] else "Constructive"
        except Exception as exc:
            print(f"[warn] Options fetch failed for {label}: {exc}", file=sys.stderr)

    return macro, options


# ---------------------------------------------------------------------------
# Universe Fetcher (NSE EQUITY_L.csv + live bsedata / optional bse_equity.csv)
# ---------------------------------------------------------------------------
def _norm_company_name(name: str) -> str:
    """Normalize company names for NSE/BSE cross-exchange deduplication."""
    s = str(name or "").lower()
    for suffix in (" limited", " ltd.", " ltd", " (india)", " india", " private", " pvt"):
        s = s.replace(suffix, "")
    return "".join(ch for ch in s if ch.isalnum())


def fetch_universe() -> Tuple[List[Tuple[str, str]], int, int]:
    """Returns list of (yf_ticker, exchange), nse_count, bse_exclusive_count."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    nse_symbols: List[str] = []
    nse_names_norm: set = set()
    bse_exclusive: List[str] = []

    try:
        r = requests.get("https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv", headers=headers, timeout=15)
        if r.status_code == 200 and "SYMBOL" in r.text:
            df_nse = pd.read_csv(io.StringIO(r.text))
            df_nse.columns = [c.strip() for c in df_nse.columns]
            if "SERIES" in df_nse.columns:
                df_nse = df_nse[df_nse["SERIES"].astype(str).str.strip() == "EQ"]
            nse_symbols = [str(s).strip() for s in df_nse["SYMBOL"].dropna().unique().tolist() if str(s).strip()]
            if "NAME OF COMPANY" in df_nse.columns:
                nse_names_norm = {
                    _norm_company_name(nm) for nm in df_nse["NAME OF COMPANY"].dropna().tolist() if _norm_company_name(nm)
                }
    except Exception as exc:
        print(f"[warn] NSE EQUITY_L fetch failed ({exc}), using 120-stock fallback.", file=sys.stderr)

    if len(nse_symbols) < 50:
        nse_symbols = list(FALLBACK_NSE_120)

    nse_set = {s.upper() for s in nse_symbols}

    # 1) Optional BSE-exclusive CSV drop-in if placed in repo root
    bse_csv = Path("bse_equity.csv")
    if bse_csv.exists():
        try:
            df_bse = pd.read_csv(bse_csv)
            for col in ("Security Id", "SYMBOL", "symbol", "Security Code"):
                if col in df_bse.columns:
                    vals = df_bse[col].dropna().astype(str).str.strip().tolist()
                    bse_exclusive = [v for v in vals if v.upper() not in nse_set]
                    break
        except Exception as exc:
            print(f"[warn] bse_equity.csv parse error: {exc}", file=sys.stderr)

    # 2) Automatic live BSE-exclusive fetch via bsedata (no manual CSV needed)
    if not bse_exclusive:
        try:
            from bsedata.bse import BSE

            bse = BSE(update_codes=True)
            codes = bse.getScripCodes() or {}
            seen_codes = set()
            for code, cname in codes.items():
                code_s = str(code).strip()
                if not code_s or not code_s.isdigit() or code_s in seen_codes:
                    continue
                nm_norm = _norm_company_name(cname)
                if nm_norm and nm_norm in nse_names_norm:
                    continue
                seen_codes.add(code_s)
                bse_exclusive.append(code_s)
            print(f"      bsedata fetched {len(codes)} total BSE scrips ({len(bse_exclusive)} exclusive after NSE dedupe)")
        except Exception as exc:
            print(f"[warn] bsedata live fetch failed ({exc}); continuing with NSE universe.", file=sys.stderr)

    universe = [(f"{s}.NS", "NSE") for s in nse_symbols] + [(f"{s}.BO", "BSE") for s in bse_exclusive]
    return universe, len(nse_symbols), len(bse_exclusive)


def next_trading_day_label(now_ist: dt.datetime) -> str:
    d = now_ist.date()
    if now_ist.hour >= 15 and now_ist.minute >= 30:
        d += dt.timedelta(days=1)
    while d.weekday() >= 5:
        d += dt.timedelta(days=1)
    return d.strftime("%a, %d %b %Y")


def run_scanner() -> Dict[str, Any]:
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    now_ist = dt.datetime.now(ist)

    print("[1/4] Fetching macro cues & dynamic Options Desk data...")
    macro, options = fetch_macro_and_options()

    print("[2/4] Loading NSE/BSE universe...")
    universe, nse_count, bse_count = fetch_universe()
    print(f"      Universe: {nse_count} NSE + {bse_count} BSE-exclusive = {len(universe)} total")

    print("[3/4] Stage 1 technical + liquidity + anti-chase pre-screen...")
    candidates: List[Dict[str, Any]] = []
    for i in range(0, len(universe), BATCH_SIZE):
        batch = universe[i : i + BATCH_SIZE]
        tickers = [t for t, _ in batch]
        ex_map = {t: ex for t, ex in batch}
        try:
            data = yf.download(tickers, period="3mo", group_by="ticker", auto_adjust=False, progress=False, threads=True)
        except Exception as exc:
            print(f"[warn] Batch {i // BATCH_SIZE + 1} download failed: {exc}", file=sys.stderr)
            continue

        for sym in tickers:
            try:
                df = data[sym] if isinstance(data.columns, pd.MultiIndex) else data
                df = df.dropna(subset=["Close", "Volume"])
                if len(df) < 22:
                    continue
                close = float(df["Close"].iloc[-1])
                prev_close = float(df["Close"].iloc[-2])
                high = float(df["High"].iloc[-1])
                low = float(df["Low"].iloc[-1])
                vol = float(df["Volume"].iloc[-1])
                avg_vol20 = float(df["Volume"].iloc[-21:-1].mean())
                if close < MIN_PRICE or avg_vol20 <= 0 or prev_close <= 0:
                    continue

                avg_turnover_cr = (avg_vol20 * close) / 1e7
                if avg_turnover_cr < MIN_AVG_TURNOVER_CR:
                    continue

                ret_1d = ((close / prev_close) - 1.0) * 100.0
                if ret_1d < FALLING_KNIFE_PCT:
                    continue

                vol_ratio = vol / avg_vol20
                rng = high - low
                close_strength = (close - low) / rng if rng > 0 else 0.5
                sma20 = float(df["Close"].rolling(20).mean().iloc[-1])
                sma50 = float(df["Close"].rolling(min(50, len(df))).mean().iloc[-1])
                rsi = compute_rsi(df["Close"])
                high_52 = float(df["High"].max())
                dist_52h = max(0.0, ((high_52 - close) / high_52) * 100.0) if high_52 > 0 else 10.0

                accum_score = compute_signed_accum_score(ret_1d, vol_ratio, close_strength, rsi, close >= sma20, close >= sma50)
                chase_pen, _ = anti_chase_penalty(ret_1d, dist_52h)
                stage1_score = clamp(accum_score - chase_pen * 0.75)

                candidates.append({
                    "yf_ticker": sym,
                    "ticker": sym.replace(".NS", "").replace(".BO", ""),
                    "exchange": ex_map[sym],
                    "ltp": round(close, 2),
                    "change_pct": round(ret_1d, 2),
                    "vol_ratio": round(vol_ratio, 2),
                    "rsi": round(rsi, 1),
                    "support": round(float(df["Low"].tail(10).min()), 2),
                    "resistance": round(float(df["High"].tail(10).max()), 2),
                    "dist_from_52w_high_pct": round(dist_52h, 2),
                    "avg_turnover_cr": round(avg_turnover_cr, 2),
                    "accum_score": round(accum_score, 1),
                    "stage1_score": round(stage1_score, 1),
                })
            except Exception:
                continue

    candidates.sort(key=lambda x: x["stage1_score"], reverse=True)
    finalists = candidates[:STAGE1_FINALISTS]
    print(f"      Liquid passed: {len(candidates)} | Stage 2 finalists: {len(finalists)}")

    print("[4/4] Stage 2 Buffett Quality + P/E ceiling deep analysis...")
    scored: List[Dict[str, Any]] = []
    for item in finalists:
        try:
            t_obj = yf.Ticker(item["yf_ticker"])
            info = t_obj.info or {}
            name = str(info.get("longName") or info.get("shortName") or item["ticker"])
            sector = str(info.get("sector") or "")
            industry = str(info.get("industry") or "")
            mcap = safe_float(info.get("marketCap"))
            mcap_cr = round(mcap / 1e7, 1) if mcap else None
            trailing_pe = safe_float(info.get("trailingPE"))
            forward_pe = safe_float(info.get("forwardPE"))
            div_y = safe_float(info.get("dividendYield"), 0.0) or 0.0
            if div_y < 1.0:  # Yahoo returns decimal sometimes (e.g. 0.029)
                div_y_pct = div_y * 100.0
            else:
                div_y_pct = div_y

            metrics = {
                **item,
                "name": name,
                "sector": sector,
                "industry": industry,
                "is_financial": is_financial_company(sector, industry, name),
                "roe": safe_float(info.get("returnOnEquity")),
                "operating_margin": safe_float(info.get("operatingMargins")),
                "profit_margin": safe_float(info.get("profitMargins")),
                "debt_to_equity": safe_float(info.get("debtToEquity")),
                "current_ratio": safe_float(info.get("currentRatio")),
                "free_cashflow": safe_float(info.get("freeCashflow")),
                "market_cap": mcap,
                "earnings_growth": safe_float(info.get("earningsGrowth")),
                "revenue_growth": safe_float(info.get("revenueGrowth")),
                "trailing_pe": trailing_pe,
                "forward_pe": forward_pe,
                "price_to_book": safe_float(info.get("priceToBook")),
                "dividend_yield_pct": round(div_y_pct, 2),
                "ret_1d": item["change_pct"],
            }
            res = score_stage2_buffett(metrics, macro)

            bucket = "Large-Cap Core" if (mcap_cr is not None and mcap_cr >= LARGE_CAP_THRESHOLD_CR) else "Mid/Small Momentum"
            pe_disp = round(trailing_pe, 1) if trailing_pe else None
            eps_disp = safe_float(info.get("trailingEps"))
            eps_disp = round(eps_disp, 2) if eps_disp else None

            news_list = []
            try:
                for n in (t_obj.news or [])[:3]:
                    content = n.get("content", {}) if isinstance(n, dict) else {}
                    title = n.get("title") or content.get("title")
                    link = n.get("link") or (content.get("canonicalUrl") or {}).get("url")
                    if title and link:
                        news_list.append({"title": title, "url": link})
            except Exception:
                pass

            reason_parts = [f"Score {res['score']:.0f}/100 ({bucket})"]
            if pe_disp is not None:
                reason_parts.append(f"P/E {pe_disp}x")
            if div_y_pct >= 0.5:
                reason_parts.append(f"Div {div_y_pct:.1f}%")
            reason_parts.append(f"Vol {item['vol_ratio']}x")

            scored.append({
                "ticker": item["ticker"],
                "name": name,
                "exchange": item["exchange"],
                "bucket": bucket,
                "ltp": item["ltp"],
                "change_pct": item["change_pct"],
                "score": round(res["score"]),
                "cat": "value" if (pe_disp and pe_disp <= 24) else "momentum",
                "tag": bucket,
                "pe": pe_disp,
                "eps": eps_disp,
                "div_yield": round(div_y_pct, 2),
                "market_cap_cr": mcap_cr,
                "vol_ratio": item["vol_ratio"],
                "rsi": item["rsi"],
                "support": item["support"],
                "resistance": item["resistance"],
                "reason": " · ".join(reason_parts),
                "thesis": (
                    f"{name} passed the Buffett Quality + Margin-of-Safety screen with "
                    f"Moat {res['components']['moat']:.0f}, Balance Sheet {res['components']['balance_sheet']:.0f}, "
                    f"Valuation {res['components']['margin_of_safety']:.0f}, and signed accumulation {res['components']['accum']:.0f}."
                ),
                "risks": res["flags"] if res["flags"] else ["Overnight global cues & opening gap risk."],
                "news": news_list,
            })
        except Exception:
            continue

    scored.sort(key=lambda x: x["score"], reverse=True)
    final_picks = scored[:FINAL_PICKS_COUNT]
    large_cap_core = [p for p in scored if p["bucket"] == "Large-Cap Core"][:6]
    mid_small_momentum = [p for p in scored if p["bucket"] != "Large-Cap Core"][:6]

    payload = {
        "updated_at": now_ist.strftime("%d %b %Y, %H:%M IST"),
        "next_session": next_trading_day_label(now_ist),
        "mode": "Buffett Quality + Margin-of-Safety v3 (Anti-Chase + P/E Cap + Live Options Desk)",
        "stats": {
            "nse_count": nse_count,
            "bse_exclusive_count": bse_count,
            "total_scanned": len(universe),
            "liquid_passed": len(candidates),
            "deep_analyzed": len(finalists),
            "final_picks": len(final_picks),
        },
        "macro": macro,
        "options": options,
        "picks": final_picks,
        "buckets": {
            "large_cap_core": large_cap_core,
            "mid_small_momentum": mid_small_momentum,
        },
    }
    return payload


def main() -> None:
    t0 = time.time()
    payload = run_scanner()
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    elapsed = time.time() - t0
    print(f"[done] Wrote {OUTPUT_PATH} ({len(payload['picks'])} picks, {len(payload['options']['indices'])} options indices) in {elapsed:.1f}s")


if __name__ == "__main__":
    main()