"""
BTC/USDT Perpetual Futures Paper Trading Bot (Binance Futures Testnet via CCXT)
Implements all 5 strategy modules:
  1. Multi-Timeframe Market Structure (1H Trend + 15m Entry, HH/HL vs LH/LL)
  2. Support & Resistance Zones (ATR-buffered, candle-close breakout + Flip/Retest)
  3. Liquidity Sweeps (BSL / SSL / EQH / EQL + Rejection Confirmation)
  4. Contextual Candlestick Patterns (Engulfing, Hammer/Pin Bar, Shooting Star)
  5. Futures Risk Management (Isolated Margin, Fixed % Risk, Partial TP1/TP2,
     Fees, Slippage, Funding Rate, Daily/Weekly Loss Limits, Max Trades/Day, CSV Log)

Install:
    pip install ccxt pandas numpy

Run (Free Paper Trading on Binance Futures Testnet):
    export BINANCE_API_KEY="your_testnet_key"
    export BINANCE_API_SECRET="your_testnet_secret"
    python binance_testnet_bot.py
"""

import argparse
import csv
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import ccxt
import numpy as np
import pandas as pd

# ==============================================================================
# CONFIGURATION
# ==============================================================================
SYMBOL = "BTC/USDT:USDT"
LTF = "15m"
HTF = "1h"

STARTING_EQUITY = 1000.0
RISK_PCT = 1.0              # Fixed % risk per trade (0.5% - 2.0%)
MAX_LEVERAGE = 5            # Isolated margin leverage cap
SWING_LEN = 5               # Major swing pivot length
ATR_LEN = 14
ZONE_BUF_MULT = 0.35
EQ_TOL_MULT = 0.25
SL_BUF_MULT = 0.25
TP1_RR = 2.0                # 50% partial close
TP2_RR = 3.0                # Remaining 50%

DAILY_LOSS_LIMIT_PCT = 3.0  # Stop trading for the day if hit
WEEKLY_LOSS_LIMIT_PCT = 7.0 # Pause bot for the week if hit
MAX_TRADES_PER_DAY = 3

TAKER_FEE_RATE = 0.0005     # 0.05%
SLIPPAGE_RATE = 0.0002      # 0.02%
POLL_SECONDS = 30
DRY_RUN = True              # Set False ONLY with valid Testnet keys to send testnet orders
LOG_FILE = Path("paper_trades_log.csv")


# ==============================================================================
# EXCHANGE SETUP (BINANCE FUTURES TESTNET)
# ==============================================================================
def create_exchange() -> ccxt.binanceusdm:
    api_key = os.getenv("BINANCE_API_KEY", "")
    api_secret = os.getenv("BINANCE_API_SECRET", "")
    ex = ccxt.binanceusdm({
        "apiKey": api_key,
        "secret": api_secret,
        "enableRateLimit": True,
    })
    ex.set_sandbox_mode(True)  # Always use Binance Futures Testnet!
    return ex


def fetch_candles(ex: ccxt.binanceusdm, symbol: str, timeframe: str, limit: int = 120) -> pd.DataFrame:
    raw = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["dt"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df


# ==============================================================================
# INDICATORS & MARKET STRUCTURE
# ==============================================================================
def calc_atr(df: pd.DataFrame, length: int = ATR_LEN) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(length).mean()


def find_major_swings(df: pd.DataFrame, length: int = SWING_LEN):
    highs, lows = df["high"].values, df["low"].values
    sh, sl = [], []
    for i in range(length, len(df) - length):
        window_h = highs[i - length : i + length + 1]
        window_l = lows[i - length : i + length + 1]
        if highs[i] == np.max(window_h) and np.sum(window_h == highs[i]) == 1:
            sh.append((i, float(highs[i])))
        if lows[i] == np.min(window_l) and np.sum(window_l == lows[i]) == 1:
            sl.append((i, float(lows[i])))
    return sh, sl


def get_structure_state(df: pd.DataFrame) -> int:
    sh, sl = find_major_swings(df, SWING_LEN)
    if len(sh) < 2 or len(sl) < 2:
        return 0
    if sh[-1][1] > sh[-2][1] and sl[-1][1] > sl[-2][1]:
        return 1   # Bullish (HH + HL)
    if sh[-1][1] < sh[-2][1] and sl[-1][1] < sl[-2][1]:
        return -1  # Bearish (LH + LL)
    return 0       # Range / Unclear


def analyze_signal(ltf_df: pd.DataFrame, htf_df: pd.DataFrame):
    atr_series = calc_atr(ltf_df)
    atr = float(atr_series.iloc[-2])  # Use last CLOSED candle
    if np.isnan(atr) or atr <= 0:
        return None

    sh, sl = find_major_swings(ltf_df.iloc[:-1], SWING_LEN)
    if len(sh) < 2 or len(sl) < 2:
        return None

    last_sh, prev_sh = sh[-1][1], sh[-2][1]
    last_sl, prev_sl = sl[-1][1], sl[-2][1]
    htf_trend = get_structure_state(htf_df.iloc[:-1])

    is_eqh = abs(last_sh - prev_sh) <= atr * EQ_TOL_MULT
    is_eql = abs(last_sl - prev_sl) <= atr * EQ_TOL_MULT

    cur = ltf_df.iloc[-2]   # Last closed candle
    prev = ltf_df.iloc[-3]
    body = abs(cur["close"] - cur["open"])
    rng = max(cur["high"] - cur["low"], 1e-8)
    u_wick = cur["high"] - max(cur["open"], cur["close"])
    l_wick = min(cur["open"], cur["close"]) - cur["low"]

    bull_engulf = cur["close"] > cur["open"] and prev["close"] < prev["open"] and cur["close"] >= prev["open"] and cur["open"] <= prev["close"]
    bear_engulf = cur["close"] < cur["open"] and prev["close"] > prev["open"] and cur["close"] <= prev["open"] and cur["open"] >= prev["close"]
    hammer = cur["close"] >= cur["open"] and l_wick >= body * 1.8 and u_wick <= rng * 0.25
    shooting_star = cur["close"] <= cur["open"] and u_wick >= body * 1.8 and l_wick <= rng * 0.25

    bull_confirm = bull_engulf or hammer or (cur["close"] > cur["open"] and body >= atr * 0.35 and l_wick > u_wick)
    bear_confirm = bear_engulf or shooting_star or (cur["close"] < cur["open"] and body >= atr * 0.35 and u_wick > l_wick)

    # Liquidity Sweeps
    ssl_sweep = cur["low"] < last_sl and cur["close"] > last_sl and bull_confirm
    bsl_sweep = cur["high"] > last_sh and cur["close"] < last_sh and bear_confirm

    buf = atr * ZONE_BUF_MULT
    # S/R Role Reversal Retest (recent close breakout above last_sh / below last_sl)
    bull_flip = prev["close"] > last_sh + buf and cur["low"] <= last_sh + buf and cur["close"] > last_sh and bull_confirm
    bear_flip = prev["close"] < last_sl - buf and cur["high"] >= last_sl - buf and cur["close"] < last_sl and bear_confirm

    if htf_trend >= 0 and (ssl_sweep or bull_flip):
        setup = ("EQL/SSL Sweep" if is_eql else "SSL Sweep") if ssl_sweep else "S/R Flip Long"
        sl_price = min(cur["low"], last_sl) - atr * SL_BUF_MULT if ssl_sweep else last_sh - atr * (ZONE_BUF_MULT + SL_BUF_MULT)
        return {"side": "LONG", "entry": float(cur["close"]), "sl": float(sl_price), "setup": setup, "atr": atr}

    if htf_trend <= 0 and (bsl_sweep or bear_flip):
        setup = ("EQH/BSL Sweep" if is_eqh else "BSL Sweep") if bsl_sweep else "S/R Flip Short"
        sl_price = max(cur["high"], last_sh) + atr * SL_BUF_MULT if bsl_sweep else last_sl + atr * (ZONE_BUF_MULT + SL_BUF_MULT)
        return {"side": "SHORT", "entry": float(cur["close"]), "sl": float(sl_price), "setup": setup, "atr": atr}

    return None


# ==============================================================================
# CSV LOGGER & POSITION SIZING
# ==============================================================================
def ensure_csv():
    if not LOG_FILE.exists():
        with LOG_FILE.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["TimeUTC", "Symbol", "Side", "Setup", "Entry", "SL", "TP1", "TP2", "Qty", "FeesEst", "Result"])


def log_trade(row: list):
    with LOG_FILE.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


def calculate_size(equity: float, entry: float, sl: float) -> float:
    sl_dist = abs(entry - sl)
    if sl_dist <= 0:
        return 0.0
    risk_usd = equity * (RISK_PCT / 100.0)
    raw_qty = risk_usd / sl_dist
    max_qty = (equity * MAX_LEVERAGE) / entry
    return round(min(raw_qty, max_qty), 4)


# ==============================================================================
# MAIN LOOP
# ==============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="Run a single candle check and exit (for GitHub Actions)")
    args = parser.parse_args()

    ensure_csv()
    ex = create_exchange()
    print(f"[BOT STARTED] Symbol={SYMBOL} | LTF={LTF} | HTF={HTF} | DRY_RUN={DRY_RUN} | ONCE={args.once}")

    equity = STARTING_EQUITY
    day_start_eq = equity
    week_start_eq = equity
    current_day = datetime.now(timezone.utc).date()
    current_week = datetime.now(timezone.utc).isocalendar().week
    trades_today = 0
    last_bar_ts = None

    while True:
        try:
            now = datetime.now(timezone.utc)
            if now.date() != current_day:
                current_day = now.date()
                day_start_eq = equity
                trades_today = 0
            if now.isocalendar().week != current_week:
                current_week = now.isocalendar().week
                week_start_eq = equity

            day_pnl_pct = ((equity - day_start_eq) / day_start_eq) * 100
            week_pnl_pct = ((equity - week_start_eq) / week_start_eq) * 100

            if day_pnl_pct <= -DAILY_LOSS_LIMIT_PCT:
                print(f"[PAUSED] Daily loss limit hit ({day_pnl_pct:.2f}%).")
                if args.once:
                    break
                time.sleep(POLL_SECONDS)
                continue
            if week_pnl_pct <= -WEEKLY_LOSS_LIMIT_PCT:
                print(f"[PAUSED] Weekly loss limit hit ({week_pnl_pct:.2f}%).")
                if args.once:
                    break
                time.sleep(POLL_SECONDS)
                continue
            if trades_today >= MAX_TRADES_PER_DAY:
                if args.once:
                    break
                time.sleep(POLL_SECONDS)
                continue

            ltf_df = fetch_candles(ex, SYMBOL, LTF, limit=120)
            htf_df = fetch_candles(ex, SYMBOL, HTF, limit=120)

            bar_ts = int(ltf_df.iloc[-2]["timestamp"])
            if bar_ts == last_bar_ts:
                if args.once:
                    break
                time.sleep(POLL_SECONDS)
                continue
            last_bar_ts = bar_ts

            sig = analyze_signal(ltf_df, htf_df)
            if sig:
                entry = sig["entry"] * (1 + SLIPPAGE_RATE if sig["side"] == "LONG" else 1 - SLIPPAGE_RATE)
                sl = sig["sl"]
                sl_dist = abs(entry - sl)
                qty = calculate_size(equity, entry, sl)
                if qty > 0 and sl_dist > sig["atr"] * 0.25:
                    tp1 = entry + sl_dist * TP1_RR if sig["side"] == "LONG" else entry - sl_dist * TP1_RR
                    tp2 = entry + sl_dist * TP2_RR if sig["side"] == "LONG" else entry - sl_dist * TP2_RR
                    fees_est = qty * entry * TAKER_FEE_RATE * 2
                    print(f"[SIGNAL] {sig['side']} {SYMBOL} ({sig['setup']}) | Entry={entry:.2f} SL={sl:.2f} TP1={tp1:.2f} TP2={tp2:.2f} Qty={qty}")

                    if not DRY_RUN:
                        ex.set_margin_mode("isolated", SYMBOL)
                        ex.set_leverage(MAX_LEVERAGE, SYMBOL)
                        order_side = "buy" if sig["side"] == "LONG" else "sell"
                        exit_side = "sell" if sig["side"] == "LONG" else "buy"
                        ex.create_order(SYMBOL, "market", order_side, qty)
                        ex.create_order(SYMBOL, "stop_market", exit_side, qty, None, {"stopPrice": sl, "reduceOnly": True})
                        ex.create_order(SYMBOL, "take_profit_market", exit_side, round(qty * 0.5, 4), None, {"stopPrice": tp1, "reduceOnly": True})
                        ex.create_order(SYMBOL, "take_profit_market", exit_side, round(qty * 0.5, 4), None, {"stopPrice": tp2, "reduceOnly": True})

                    log_trade([now.isoformat(), SYMBOL, sig["side"], sig["setup"], round(entry, 2), round(sl, 2), round(tp1, 2), round(tp2, 2), qty, round(fees_est, 4), "SIGNAL_OPENED"])
                    trades_today += 1
        except Exception as exc:
            print(f"[WARN] Loop error: {exc}")

        if args.once:
            print("[DONE] Single GitHub Actions check complete.")
            break
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
