import os, json, pytz, requests
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime

TELEGRAM_BOT_TOKEN = "9180552756:AAEVWaXzlNFov5COa9yUHqXm1nwc__XbRco"
TELEGRAM_CHAT_ID = "5140205255"

MIN_ADX = 28.0
VOL_MULTIPLIER = 1.5
MAX_CHASE_PCT = 0.0015
STATE_FILE = "active_trades.json"
IST = pytz.timezone("Asia/Kolkata")

NIFTY_50 = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "AXISBANK.NS",
    "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "BEL.NS", "BHARTIARTL.NS",
    "CIPLA.NS", "COALINDIA.NS", "DRREDDY.NS", "EICHERMOT.NS", "ETERNAL.NS",
    "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS", "HEROMOTOCO.NS",
    "HINDALCO.NS", "HINDUNILVR.NS", "ICICIBANK.NS", "INDUSINDBK.NS", "INFY.NS",
    "ITC.NS", "JIOFIN.NS", "JSWSTEEL.NS", "KOTAKBANK.NS", "LT.NS",
    "M&M.NS", "MARUTI.NS", "NESTLEIND.NS", "NTPC.NS", "ONGC.NS",
    "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS", "SBIN.NS", "SHRIRAMFIN.NS",
    "SUNPHARMA.NS", "TCS.NS", "TATACONSUM.NS", "TMPV.NS", "TATASTEEL.NS",
    "TECHM.NS", "TITAN.NS", "TRENT.NS", "ULTRACEMCO.NS", "WIPRO.NS"
]

def send_telegram(msg):
    url = "https://" + "api.telegram.org/bot" + TELEGRAM_BOT_TOKEN.strip() + "/sendMessage"
    requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=10)

def prepare_df(raw_df):
    df = raw_df.copy().dropna(subset=["Close"])
    if df.empty: return pd.DataFrame()
    df = df.reset_index()
    t_col = "Datetime" if "Datetime" in df.columns else "Date"
    df["Timestamp"] = pd.to_datetime(df[t_col])
    df["Timestamp"] = df["Timestamp"].dt.tz_localize("UTC").dt.tz_convert(IST) if df["Timestamp"].dt.tz is None else df["Timestamp"].dt.tz_convert(IST)
    return df[["Timestamp", "Open", "High", "Low", "Close", "Volume"]]

def add_indicators(df):
    df = df.copy()
    df["BB_Mid"] = df["Close"].rolling(20).mean()
    std = df["Close"].rolling(20).std()
    df["BB_Upper"], df["BB_Lower"] = df["BB_Mid"] + (2 * std), df["BB_Mid"] - (2 * std)
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Mid"]

    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    up, dn = h - h.shift(1), l.shift(1) - l
    atr = tr.ewm(alpha=1/14, adjust=False).mean()
    pdi = 100 * (pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index).ewm(alpha=1/14, adjust=False).mean() / atr)
    mdi = 100 * (pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index).ewm(alpha=1/14, adjust=False).mean() / atr)
    df["ADX"] = (100 * ((pdi - mdi).abs() / (pdi + mdi))).ewm(alpha=1/14, adjust=False).mean()

    df["Date"] = df["Timestamp"].dt.date
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["VWAP"] = (tp * df["Volume"]).groupby(df["Date"]).cumsum() / df["Volume"].groupby(df["Date"]).cumsum().replace(0, np.nan)
    df["EMA_9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["Vol_MA20"] = df["Volume"].rolling(20).mean()
    return df

def main():
    now = datetime.now(IST)
    today_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M")

    # Skip before 9:15 AM or after 3:15 PM IST
    if (now.hour == 9 and now.minute < 15) or now.hour < 9 or now.hour > 15 or (now.hour == 15 and now.minute > 15):
        send_telegram(f"🧪 <b>GitHub Cloud Test OK!</b> ({time_str} IST) — Ready for 9:15 AM market open.")
        print("Outside NSE market hours.")
        return

    # Load today's active trades saved from earlier runs
    history = []
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            saved = json.load(f)
            if saved.get("date") == today_str:
                history = saved.get("trades", [])

    b15 = yf.download(NIFTY_50, interval="15m", period="5d", group_by="ticker", progress=False, auto_adjust=False, threads=True)
    b5 = yf.download(NIFTY_50, interval="5m", period="5d", group_by="ticker", progress=False, auto_adjust=False, threads=True)
    top_15, top_5 = set(b15.columns.get_level_values(0)), set(b5.columns.get_level_values(0))

    # 1. Check exits on today's active recommendations
    for rec in history:
        if rec["status"] != "ACTIVE":
            continue
        try:
            s5 = add_indicators(prepare_df(b5[rec["ticker"]]))
            c5, p5, last6 = s5.iloc[-1], s5.iloc[-2], s5.iloc[-6:]
            px, vwap, ema9 = float(c5["Close"]), float(c5["VWAP"]), float(c5["EMA_9"])
            adx_now, adx_prev = float(c5["ADX"]), float(p5["ADX"])
            reason = None

            if rec["side"] == "BUY":
                pct = (px - rec["entry"]) / rec["entry"] * 100
                if px <= rec["sl"]: reason = "Hard 0.8% SL"
                elif px < vwap: reason = "Below VWAP"
                elif last6["High"].is_monotonic_decreasing: reason = "6-Candle Stall"
                elif px > rec["entry"] * 1.005 and ((adx_prev > 40 and adx_now < adx_prev) or px < ema9): reason = "9EMA/ADX Trail"
            else:
                pct = (rec["entry"] - px) / rec["entry"] * 100
                if px >= rec["sl"]: reason = "Hard 0.8% SL"
                elif px > vwap: reason = "Above VWAP"
                elif last6["Low"].is_monotonic_increasing: reason = "6-Candle Stall"
                elif px < rec["entry"] * 0.995 and ((adx_prev > 40 and adx_now < adx_prev) or px > ema9): reason = "9EMA/ADX Trail"

            if reason:
                rec["status"] = "EXITED"
                send_telegram(f"🚨 <b>EXIT NOW: {rec['name']} ({rec['side']})</b>\n🕒 {rec['time']} ➡️ {time_str} IST\n💰 Entry: ₹{rec['entry']:.2f} ➡️ Exit: <b>₹{px:.2f} ({pct:+.2f}%)</b>\n⚠️ {reason}")
        except Exception:
            continue

    # 2. Scan all 50 stocks for new Buy & Short signals
    for ticker in NIFTY_50:
        try:
            if ticker not in top_15 or ticker not in top_5: continue
            df15, df5 = prepare_df(b15[ticker]), prepare_df(b5[ticker])
            if len(df15) < 25 or len(df5) < 25: continue

            c15 = add_indicators(df15).iloc[-1]
            s5 = add_indicators(df5)
            c5, p5 = s5.iloc[-1], s5.iloc[-2]
            px, adx_now, adx_prev = float(c5["Close"]), float(c5["ADX"]), float(p5["ADX"])
            vol_ratio = float(c5["Volume"]) / float(c5["Vol_MA20"]) if float(c5["Vol_MA20"]) > 0 else 0
            name = ticker.replace(".NS", "")

            if (adx_now > MIN_ADX) and (adx_now > adx_prev) and (float(c5["BB_Width"]) > float(p5["BB_Width"])) and (vol_ratio >= VOL_MULTIPLIER):
                side = None
                if (c15["Close"] > c15["BB_Mid"]) and (px > c5["BB_Upper"]) and (px > c5["VWAP"]):
                    side, lim, sl, lbl, emoji = "BUY", round(px * (1 + MAX_CHASE_PCT), 2), round(px * 0.992, 2), "Max Limit", "✅"
                elif (c15["Close"] < c15["BB_Mid"]) and (px < c5["BB_Lower"]) and (px < c5["VWAP"]):
                    side, lim, sl, lbl, emoji = "SHORT", round(px * (1 - MAX_CHASE_PCT), 2), round(px * 1.008, 2), "Min Limit", "🔻"

                if side and not any(r["ticker"] == ticker and r["side"] == side and r["status"] == "ACTIVE" for r in history):
                    history.append({"time": time_str, "ticker": ticker, "name": name, "side": side, "entry": px, "sl": sl, "status": "ACTIVE"})
                    send_telegram(f"{emoji} <b>{side}: {name}</b>\n🕒 {time_str} IST\n💵 Entry: <b>₹{px:.2f}</b> | {lbl}: <b>₹{lim:.2f}</b>\n🛡️ SL: <b>₹{sl:.2f}</b> | ADX: {adx_now:.1f}↑ | Vol: {vol_ratio:.1f}x")
        except Exception:
            continue

    with open(STATE_FILE, "w") as f:
        json.dump({"date": today_str, "trades": history}, f)

if __name__ == "__main__":
    main()
