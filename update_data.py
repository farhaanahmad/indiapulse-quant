import json
from datetime import datetime, timezone, timedelta
import pandas as pd
import yfinance as yf

TICKERS = {
    "RELIANCE.NS": ("RELIANCE", "Reliance Industries Ltd", "Energy"),
    "TCS.NS": ("TCS", "Tata Consultancy Services Ltd", "IT Services"),
    "INFY.NS": ("INFY", "Infosys Ltd", "IT Services"),
    "HDFCBANK.NS": ("HDFCBANK", "HDFC Bank Ltd", "Banking"),
    "ICICIBANK.NS": ("ICICIBANK", "ICICI Bank Ltd", "Banking"),
    "SUNPHARMA.NS": ("SUNPHARMA", "Sun Pharmaceutical Industries Ltd", "Pharma"),
    "ITC.NS": ("ITC", "ITC Ltd", "FMCG"),
    "BHARTIARTL.NS": ("BHARTIARTL", "Bharti Airtel Ltd", "Telecom"),
    "LT.NS": ("LT", "Larsen & Toubro Ltd", "Infra & Capex"),
    "NTPC.NS": ("NTPC", "NTPC Ltd", "Power & Utilities"),
    "HAL.NS": ("HAL", "Hindustan Aeronautics Ltd", "Defence"),
    "M&M.NS": ("M&M", "Mahindra & Mahindra Ltd", "Auto"),
}

def safe_float(val, default=0.0):
    try:
        return round(float(val), 2)
    except (TypeError, ValueError):
        return default

# 1. Fetch US 10Y Treasury Yield from FRED (no API key needed)
try:
    fred_df = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10")
    fred_df["DGS10"] = pd.to_numeric(fred_df["DGS10"], errors="coerce")
    us10y = safe_float(fred_df["DGS10"].dropna().iloc[-1], 5.02)
except Exception:
    us10y = None

# 2. Fetch live macro indices, USD/INR, and Brent Crude
macro_symbols = {"nifty": "^NSEI", "sp500": "^GSPC", "nasdaq": "^IXIC", "usdinr": "INR=X", "brent": "BZ=F"}
macro_out = {"us10y": us10y}

for key, sym in macro_symbols.items():
    try:
        hist = yf.Ticker(sym).history(period="5d")
        if len(hist) >= 2:
            last, prev = float(hist["Close"].iloc[-1]), float(hist["Close"].iloc[-2])
            macro_out[key] = {"value": round(last, 2), "chg": round((last / prev - 1) * 100, 2)}
    except Exception:
        pass

# 3. Fetch NSE stock metrics
stocks = []
for sym, (ticker, name, sector) in TICKERS.items():
    tk = yf.Ticker(sym)
    info = tk.info or {}
    hist = tk.history(period="5d")
    if hist.empty:
        continue
    ltp = safe_float(hist["Close"].iloc[-1])
    prev = safe_float(hist["Close"].iloc[-2] if len(hist) >= 2 else ltp, ltp)
    chg = round((ltp / prev - 1) * 100, 2) if prev else 0.0
    low52 = safe_float(info.get("fiftyTwoWeekLow"), ltp * 0.85)
    high52 = safe_float(info.get("fiftyTwoWeekHigh"), ltp * 1.15)
    pe = safe_float(info.get("trailingPE"), 22.0)
    eps = safe_float(info.get("trailingEps"), round(ltp / pe, 2) if pe else 0.0)
    div_yield = safe_float((info.get("dividendYield") or 0) * 100, 0.0)

    stocks.append({
        "ticker": ticker,
        "name": name,
        "sector": sector,
        "ltp": ltp,
        "chg": chg,
        "pe": pe,
        "eps": eps,
        "divYield": div_yield,
        "low52": low52,
        "high52": high52,
    })

ist = timezone(timedelta(hours=5, minutes=30))
payload = {
    "updated_at": datetime.now(ist).strftime("%d %b %Y, %H:%M IST"),
    "macro": macro_out,
    "stocks": stocks,
}

with open("data.json", "w") as f:
    json.dump(payload, f, indent=2)
print(f"Saved data.json with {len(stocks)} stocks.")
