"""
StructureBot v3.3 — High-Quality Filtered Strategy (RVOL + HTF Lock + Cooldown + Circuit Breakers)
Upgrades from v3.0:
  1. Automatic Trade Lifecycle & PnL Engine:
       - Reads every existing trade in paper_trades_log.csv (100% backward compatible!)
       - On every 15m run, checks live 15m candles for all OPEN trades:
           * SIGNAL_OPENED -> checks SL_HIT, TP2_HIT, or TP1_HIT (moves SL to Break-Even!)
           * TP1_HIT       -> checks TP2_HIT or TP1_BE (Break-Even stop on runner)
       - Tracks real Net PnL (after 0.05% taker fees + 0.02% slippage), Win Rate, Profit Factor,
         Daily/Weekly PnL %, Total Fees, Realized + Unrealized Floating PnL, and Current Equity!
  2. Auto-Discovery Universe (MAX_COINS = 25):
       - Dynamically fetches top liquid coins (Core 5 + top 20 by 24h volume)
       - Automatically includes newly listed high-volume coins
       - Excludes stablecoins, fiat pairs, and leveraged tokens
  3. Fast Parallel Scanning (5 workers) + Geo-Block-Proof Public Fallback
  4. Saves full `portfolio` summary + `open_positions` + `top_10_coins` in bot_status.json
"""

import argparse
import concurrent.futures
import csv
import json
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import ccxt
import numpy as np
import pandas as pd

# ==============================================================================
# CONFIGURATION
# ==============================================================================
CORE_SYMBOLS = [
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "BNB/USDT",
    "XRP/USDT",
]

FALLBACK_SYMBOLS = CORE_SYMBOLS + [
    "DOGE/USDT", "ADA/USDT", "AVAX/USDT", "LINK/USDT", "DOT/USDT",
    "LTC/USDT", "BCH/USDT", "UNI/USDT", "ATOM/USDT", "NEAR/USDT",
    "APT/USDT", "ARB/USDT", "OP/USDT", "SUI/USDT", "AAVE/USDT",
    "SHIB/USDT", "PEPE/USDT", "TRX/USDT", "FIL/USDT", "ETC/USDT",
]

EXCLUDED_BASES = {
    "USDC", "FDUSD", "TUSD", "DAI", "USDP", "USDE", "PYUSD", "BUSD",
    "EUR", "GBP", "AUD", "TRY", "BRL", "PAXG", "XAUT", "USD1", "USDS",
    "USTC", "AEUR", "RLUSD", "EURC", "USDT", "USD", "WBTC", "STETH",
    "WETH", "CBETH", "USDD", "FRAX", "GUSD", "SUSD",
}
LEVERAGED_SUFFIXES = ("UP", "DOWN", "BULL", "BEAR", "3L", "3S", "5L", "5S")

AUTO_DISCOVER = True
MAX_COINS = 25
MIN_CANDLES = 100
SCAN_WORKERS = 5

LTF = "15m"
HTF = "1h"

STARTING_EQUITY = 1000.0
RISK_PCT = 1.0               # Fixed % risk per trade
MAX_LEVERAGE = 5             # Isolated margin leverage cap
SWING_LEN = 3
ATR_LEN = 14
ZONE_BUF_MULT = 0.40
EQ_TOL_MULT = 0.30
SL_BUF_MULT = 0.30
TP1_RR = 1.5                 # 50% partial close (locks profit faster + moves SL to BE)
TP2_RR = 2.8                 # Remaining 50% runner
MIN_SCORE = 70               # Raised from 60 -> 70 (higher confluence only)

MAX_TRADES_PER_DAY = 3
MIN_RVOL = 1.05              # Mandatory above-average volume (blocks dead holiday chop!)
MIN_SL_PCT = 0.0085          # Min 0.85% SL (cuts fee drag in half & avoids 15m wick stops)
SL_ATR_MULT = 2.0            # Wider ATR stop-loss (was 1.4x -> too tight)
COOLDOWN_HOURS_AFTER_SL = 4  # Same-coin cooldown after SL (blocks whipsaw flips)
DAILY_LOSS_LIMIT_PCT = 3.0   # Hard daily circuit breaker (-3% stops new entries today)
WEEKLY_LOSS_LIMIT_PCT = 7.0  # Hard weekly circuit breaker (-7% stops new entries this week)
REQUIRE_HTF_ALIGNMENT = True # LONG only when HTF=BULL, SHORT only when HTF=BEAR
TAKER_FEE_RATE = 0.0005      # 0.05% per leg (entry + exit)
SLIPPAGE_RATE = 0.0002       # 0.02%
POLL_SECONDS = 60
DRY_RUN = True
LOG_FILE = Path("paper_trades_log.csv")
STATUS_FILE = Path("bot_status.json")

CSV_HEADERS = [
    "TimeUTC", "Symbol", "Side", "Setup", "Score", "RSI", "RVOL",
    "Entry", "SL", "TP1", "TP2", "Qty", "FeesEst", "Result",
    "ExitPrice", "ExitTimeUTC", "PnLUSD", "PnLPct",
]

OPEN_RESULTS = {"SIGNAL_OPENED", "TP1_HIT", "OPEN", ""}
WIN_RESULTS = {"TP2_HIT", "TP1_BE"}
LOSS_RESULTS = {"SL_HIT"}


# ==============================================================================
# HELPERS & EXCHANGE SETUP
# ==============================================================================
def create_data_exchange() -> ccxt.binance:
    return ccxt.binance({"enableRateLimit": True})


def _http_get_json(url: str, timeout: int = 12):
    req = urllib.request.Request(url, headers={"User-Agent": "StructureBot/3.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _is_valid_base(base: str) -> bool:
    b = base.upper()
    if not b or b in EXCLUDED_BASES:
        return False
    if any(b.endswith(suf) and len(b) > len(suf) + 1 for suf in LEVERAGED_SUFFIXES):
        return False
    return b.isalnum()


def _safe_float(val, default=0.0) -> float:
    try:
        if val is None or str(val).strip() == "":
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def _parse_iso(ts: str):
    if not ts:
        return None
    try:
        s = ts.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _fmt_px(px: float) -> float:
    return round(px, 6 if abs(px) < 1 else 4)


# ==============================================================================
# DYNAMIC AUTO-DISCOVERY UNIVERSE
# ==============================================================================
def discover_top_symbols(max_coins: int = MAX_COINS):
    if not AUTO_DISCOVER:
        return CORE_SYMBOLS[:max_coins], "static_core"

    # 1. Binance.US single-call 24h ticker
    try:
        raw = _http_get_json("https://api.binance.us/api/v3/ticker/24hr", timeout=15)
        if isinstance(raw, list) and len(raw) > 20:
            ranked = []
            for item in raw:
                sym = item.get("symbol", "")
                if not sym.endswith("USDT"):
                    continue
                base = sym[:-4]
                if not _is_valid_base(base):
                    continue
                qvol = _safe_float(item.get("quoteVolume"))
                last_px = _safe_float(item.get("lastPrice"))
                if qvol > 50_000 and last_px > 0:
                    ranked.append((f"{base}/USDT", qvol))
            if ranked:
                ranked.sort(key=lambda x: x[1], reverse=True)
                selected = list(CORE_SYMBOLS)
                seen = set(selected)
                for pair, _ in ranked:
                    if pair not in seen:
                        selected.append(pair)
                        seen.add(pair)
                    if len(selected) >= max_coins:
                        break
                return selected, "binance.us"
    except Exception as exc:
        print(f"  [WARN] Auto-discovery binance.us failed: {exc}")

    # 2. Coinbase Exchange fallback
    try:
        raw = _http_get_json("https://api.exchange.coinbase.com/products", timeout=15)
        if isinstance(raw, list) and len(raw) > 20:
            cb_pairs = []
            for p in raw:
                if p.get("quote_currency") != "USD" or p.get("status") != "online" or p.get("trading_disabled"):
                    continue
                base = (p.get("base_currency") or "").upper()
                if _is_valid_base(base):
                    cb_pairs.append(f"{base}/USDT")
            if cb_pairs:
                selected = list(CORE_SYMBOLS)
                seen = set(selected)
                for pair in FALLBACK_SYMBOLS + cb_pairs:
                    if pair in cb_pairs and pair not in seen:
                        selected.append(pair)
                        seen.add(pair)
                    if len(selected) >= max_coins:
                        break
                return selected, "coinbase"
    except Exception as exc:
        print(f"  [WARN] Auto-discovery coinbase failed: {exc}")

    return FALLBACK_SYMBOLS[:max_coins], "fallback"


# ==============================================================================
# GEO-BLOCK-PROOF PUBLIC CANDLE FETCHER
# ==============================================================================
def fetch_candles(ex, symbol: str, timeframe: str, limit: int = 120, min_rows: int = MIN_CANDLES) -> pd.DataFrame:
    pair = symbol.replace("/", "")
    base = symbol.split("/")[0]
    tf_map_binance = {"15m": "15m", "1h": "1h", "4h": "4h"}
    tf_map_kraken = {"15m": 15, "1h": 60, "4h": 240}
    tf_map_cb = {"15m": 900, "1h": 3600, "4h": 14400}
    kraken_pair = {
        "BTC": "XBTUSD", "ETH": "ETHUSD", "SOL": "SOLUSD", "BNB": "BNBUSD",
        "XRP": "XRPUSD", "DOGE": "XDGUSD",
    }.get(base, f"{base}USD")

    errors = []

    # 1. Binance.US
    try:
        iv = tf_map_binance.get(timeframe, "15m")
        url = f"https://api.binance.us/api/v3/klines?symbol={pair}&interval={iv}&limit={limit}"
        raw = _http_get_json(url)
        if isinstance(raw, list) and len(raw) >= min_rows:
            df = pd.DataFrame([
                [r[0], float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])]
                for r in raw
            ], columns=["timestamp", "open", "high", "low", "close", "volume"])
            df["dt"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            df.attrs["source"] = "binance.us"
            return df
    except Exception as exc:
        errors.append(f"binance.us:{exc}")

    # 2. Coinbase Exchange
    try:
        gran = tf_map_cb.get(timeframe, 900)
        url = f"https://api.exchange.coinbase.com/products/{base}-USD/candles?granularity={gran}"
        raw = _http_get_json(url)
        if isinstance(raw, list) and len(raw) >= min_rows:
            rows = sorted(raw[:limit], key=lambda x: x[0])
            df = pd.DataFrame([
                [int(r[0]) * 1000, float(r[3]), float(r[2]), float(r[1]), float(r[4]), float(r[5])]
                for r in rows
            ], columns=["timestamp", "open", "high", "low", "close", "volume"])
            df["dt"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            df.attrs["source"] = "coinbase"
            return df
    except Exception as exc:
        errors.append(f"coinbase:{exc}")

    # 3. Kraken
    try:
        iv = tf_map_kraken.get(timeframe, 15)
        url = f"https://api.kraken.com/0/public/OHLC?pair={kraken_pair}&interval={iv}"
        data = _http_get_json(url)
        if not data.get("error"):
            res = data.get("result", {})
            key = next((k for k in res.keys() if k != "last"), None)
            if key and len(res[key]) >= min_rows:
                rows = res[key][-limit:]
                df = pd.DataFrame([
                    [int(r[0]) * 1000, float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[6])]
                    for r in rows
                ], columns=["timestamp", "open", "high", "low", "close", "volume"])
                df["dt"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
                df.attrs["source"] = "kraken"
                return df
    except Exception as exc:
        errors.append(f"kraken:{exc}")

    # 4. Binance.com fallback
    try:
        raw = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        if raw and len(raw) >= min_rows:
            df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df["dt"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            df.attrs["source"] = "binance.com"
            return df
    except Exception as exc:
        errors.append(f"binance.com:{exc}")

    raise RuntimeError(" | ".join(errors) if errors else "insufficient_history")


# ==============================================================================
# PRO INDICATORS
# ==============================================================================
def calc_atr(df: pd.DataFrame, length: int = ATR_LEN) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(length).mean()


def calc_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def calc_rsi(series: pd.Series, length: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / length, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / length, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def find_major_swings(df: pd.DataFrame, length: int = SWING_LEN):
    highs, lows = df["high"].values, df["low"].values
    sh, sl = [], []
    for i in range(length, len(df) - length):
        wh = highs[i - length : i + length + 1]
        wl = lows[i - length : i + length + 1]
        if highs[i] == np.max(wh):
            sh.append((i, float(highs[i])))
        if lows[i] == np.min(wl):
            sl.append((i, float(lows[i])))
    return sh, sl


def get_structure_state(df: pd.DataFrame) -> int:
    sh, sl = find_major_swings(df, SWING_LEN)
    if len(sh) < 2 or len(sl) < 2:
        return 0
    if sh[-1][1] > sh[-2][1] and sl[-1][1] > sl[-2][1]:
        return 1
    if sh[-1][1] < sh[-2][1] and sl[-1][1] < sl[-2][1]:
        return -1
    return 0


# ==============================================================================
# CONFLUENCE SIGNAL ENGINE
# ==============================================================================
def analyze_symbol(symbol: str, ltf_df: pd.DataFrame, htf_df: pd.DataFrame):
    closed_ltf = ltf_df.iloc[:-1].copy()
    closed_htf = htf_df.iloc[:-1].copy()

    atr = float(calc_atr(closed_ltf).iloc[-1])
    if np.isnan(atr) or atr <= 0:
        return None, {"symbol": symbol, "reason": "insufficient_atr", "long_score": 0, "short_score": 0}

    ema20_s = calc_ema(closed_ltf["close"], 20)
    ema50_s = calc_ema(closed_ltf["close"], 50)
    rsi_s = calc_rsi(closed_ltf["close"], 14)
    vol_sma = closed_ltf["volume"].rolling(20).mean()

    ema20 = float(ema20_s.iloc[-1])
    ema50 = float(ema50_s.iloc[-1])
    rsi = float(rsi_s.iloc[-1]) if not np.isnan(rsi_s.iloc[-1]) else 50.0
    v_avg = float(vol_sma.iloc[-1]) if not np.isnan(vol_sma.iloc[-1]) else 0.0
    rvol = float(closed_ltf["volume"].iloc[-1] / v_avg) if v_avg > 0 else 1.0

    htf_ema20 = float(calc_ema(closed_htf["close"], 20).iloc[-1])
    htf_ema50 = float(calc_ema(closed_htf["close"], 50).iloc[-1])
    htf_struct = get_structure_state(closed_htf)
    htf_bias = 1 if (htf_struct == 1 or htf_ema20 > htf_ema50) else -1 if (htf_struct == -1 or htf_ema20 < htf_ema50) else 0

    sh, sl = find_major_swings(closed_ltf, SWING_LEN)
    if len(sh) < 2 or len(sl) < 2:
        return None, {"symbol": symbol, "reason": "waiting_swings", "long_score": 0, "short_score": 0}

    last_sh, prev_sh = sh[-1][1], sh[-2][1]
    last_sl, prev_sl = sl[-1][1], sl[-2][1]
    is_eqh = abs(last_sh - prev_sh) <= atr * EQ_TOL_MULT
    is_eql = abs(last_sl - prev_sl) <= atr * EQ_TOL_MULT

    cur = closed_ltf.iloc[-1]
    prev = closed_ltf.iloc[-2]
    price = float(cur["close"])
    body = abs(float(cur["close"]) - float(cur["open"]))
    u_wick = float(cur["high"]) - max(float(cur["open"]), float(cur["close"]))
    l_wick = min(float(cur["open"]), float(cur["close"])) - float(cur["low"])

    bull_candle = (
        (cur["close"] > cur["open"] and prev["close"] < prev["open"] and cur["close"] >= prev["open"])
        or (l_wick >= body * 1.4 and cur["close"] >= cur["open"])
        or (cur["close"] > cur["open"] and body >= atr * 0.30)
    )
    bear_candle = (
        (cur["close"] < cur["open"] and prev["close"] > prev["open"] and cur["close"] <= prev["open"])
        or (u_wick >= body * 1.4 and cur["close"] <= cur["open"])
        or (cur["close"] < cur["open"] and body >= atr * 0.30)
    )

    buf = atr * ZONE_BUF_MULT

    # Setup 1: Liquidity Sweep
    ssl_sweep = float(cur["low"]) < last_sl and price > last_sl and bull_candle
    bsl_sweep = float(cur["high"]) > last_sh and price < last_sh and bear_candle

    # Setup 2: Multi-Bar S/R Flip / Retest
    recent_closes = closed_ltf["close"].iloc[-13:-1].values
    broke_up = any(c > last_sh + buf for c in recent_closes)
    broke_dn = any(c < last_sl - buf for c in recent_closes)
    bull_flip = broke_up and float(cur["low"]) <= last_sh + buf and price > last_sh and bull_candle
    bear_flip = broke_dn and float(cur["high"]) >= last_sl - buf and price < last_sl and bear_candle

    # Setup 3: EMA 20/50 Trend Pullback
    bull_pullback = ema20 > ema50 and float(cur["low"]) <= ema20 + atr * 0.2 and price > ema20 and bull_candle and 42 <= rsi <= 68
    bear_pullback = ema20 < ema50 and float(cur["high"]) >= ema20 - atr * 0.2 and price < ema20 and bear_candle and 32 <= rsi <= 58

    # Setup 4: High-Volume Breakout
    bull_break = price > last_sh + buf and prev["close"] <= last_sh + buf and rvol >= 1.15 and rsi < 72
    bear_break = price < last_sl - buf and prev["close"] >= last_sl - buf and rvol >= 1.15 and rsi > 28

    long_score, short_score = 0, 0
    long_reasons, short_reasons = [], []

    if htf_bias == 1:
        long_score += 20; long_reasons.append("HTF Bull")
    if htf_bias == -1:
        short_score += 20; short_reasons.append("HTF Bear")

    if ssl_sweep:
        long_score += 30; long_reasons.append("EQL/SSL Sweep" if is_eql else "SSL Sweep")
    if bsl_sweep:
        short_score += 30; short_reasons.append("EQH/BSL Sweep" if is_eqh else "BSL Sweep")

    if bull_flip:
        long_score += 25; long_reasons.append("S/R Flip")
    if bear_flip:
        short_score += 25; short_reasons.append("S/R Flip")

    if bull_pullback:
        long_score += 25; long_reasons.append("EMA Pullback")
    if bear_pullback:
        short_score += 25; short_reasons.append("EMA Pullback")

    if bull_break:
        long_score += 25; long_reasons.append("Vol Breakout")
    if bear_break:
        short_score += 25; short_reasons.append("Vol Breakout")

    if rvol >= 1.1:
        long_score += 10; short_score += 10
    if 40 <= rsi <= 68:
        long_score += 10
    if 32 <= rsi <= 60:
        short_score += 10
    if bull_candle:
        long_score += 10
    if bear_candle:
        short_score += 10

    long_score = min(100, long_score)
    short_score = min(100, short_score)

    status = {
        "symbol": symbol,
        "price": _fmt_px(price),
        "htf_bias": "BULL" if htf_bias == 1 else "BEAR" if htf_bias == -1 else "RANGE",
        "rsi": round(rsi, 1),
        "rvol": round(rvol, 2),
        "long_score": long_score,
        "short_score": short_score,
        "source": ltf_df.attrs.get("source", "unknown"),
        "reason": "scanning",
    }

    if long_score >= MIN_SCORE and long_score >= short_score and long_reasons:
        if rvol < MIN_RVOL:
            status["reason"] = f"skip: low RVOL ({rvol:.2f} < {MIN_RVOL})"
            return None, status
        if REQUIRE_HTF_ALIGNMENT and htf_bias != 1:
            status["reason"] = "skip: HTF not BULL"
            return None, status
        sl_dist = max(atr * SL_ATR_MULT, price * MIN_SL_PCT)
        sl_price = min(float(cur["low"]) - atr * SL_BUF_MULT, price - sl_dist)
        status["reason"] = f"LONG ({'+'.join(long_reasons)})"
        return {
            "symbol": symbol,
            "side": "LONG",
            "entry": price,
            "sl": sl_price,
            "score": long_score,
            "setup": " + ".join(long_reasons[:2]),
            "rsi": round(rsi, 1),
            "rvol": round(rvol, 2),
        }, status

    if short_score >= MIN_SCORE and short_score > long_score and short_reasons:
        if rvol < MIN_RVOL:
            status["reason"] = f"skip: low RVOL ({rvol:.2f} < {MIN_RVOL})"
            return None, status
        if REQUIRE_HTF_ALIGNMENT and htf_bias != -1:
            status["reason"] = "skip: HTF not BEAR"
            return None, status
        sl_dist = max(atr * SL_ATR_MULT, price * MIN_SL_PCT)
        sl_price = max(float(cur["high"]) + atr * SL_BUF_MULT, price + sl_dist)
        status["reason"] = f"SHORT ({'+'.join(short_reasons)})"
        return {
            "symbol": symbol,
            "side": "SHORT",
            "entry": price,
            "sl": sl_price,
            "score": short_score,
            "setup": " + ".join(short_reasons[:2]),
            "rsi": round(rsi, 1),
            "rvol": round(rvol, 2),
        }, status

    return None, status


# ==============================================================================
# CSV STORAGE + AUTOMATIC SL / TP1 / TP2 / PnL TRACKER
# ==============================================================================
def ensure_csv():
    if not LOG_FILE.exists():
        with LOG_FILE.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CSV_HEADERS)


def load_trades() -> list:
    """
    Loads paper_trades_log.csv safely AND auto-heals shifted legacy rows
    where an older header misaligned Score/RSI/RVOL/Entry/SL/TP1/TP2/Qty/FeesEst.
    """
    ensure_csv()
    rows = []
    with LOG_FILE.open("r", encoding="utf-8") as f:
        raw_rows = list(csv.reader(f))
    if not raw_rows:
        return rows

    header = [h.strip() for h in raw_rows[0]]
    header_is_canonical = (len(header) >= 14 and header[4] == "Score" and header[7] == "Entry")

    for cols in raw_rows[1:]:
        if not cols or not any(c.strip() for c in cols):
            continue
        cols = [c.strip() for c in cols]
        # Auto-heal: v2/v3 data rows ALWAYS have 14+ columns in exact order:
        # [TimeUTC, Symbol, Side, Setup, Score, RSI, RVOL, Entry, SL, TP1, TP2, Qty, FeesEst, Result, ...]
        if header_is_canonical or len(cols) >= 14:
            padded = cols + [""] * max(0, len(CSV_HEADERS) - len(cols))
            row = {CSV_HEADERS[i]: padded[i] for i in range(len(CSV_HEADERS))}
            # Extra guard: if Score is blank and Entry holds an integer 50..100, shift left by 1
            if row["Score"] == "" and row["Entry"].isdigit() and 50 <= int(row["Entry"]) <= 100:
                shifted = [cols[0], cols[1], cols[2], cols[3]] + cols[4:]
                shifted = [x for x in shifted if x != ""][:len(CSV_HEADERS)]
                padded2 = shifted + [""] * max(0, len(CSV_HEADERS) - len(shifted))
                row = {CSV_HEADERS[i]: padded2[i] for i in range(len(CSV_HEADERS))}
        else:
            row = {h: "" for h in CSV_HEADERS}
            for i, h in enumerate(header):
                if h in row and i < len(cols):
                    row[h] = cols[i]

        if not row["Result"]:
            row["Result"] = "SIGNAL_OPENED"
        if row["Symbol"]:
            rows.append(row)
    return rows


def save_trades(rows: list):
    with LOG_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
        writer.writeheader()
        for r in rows:
            writer.writerow({h: r.get(h, "") for h in CSV_HEADERS})


def _calc_leg_pnl(side: str, entry: float, exit_px: float, qty: float) -> float:
    """Net PnL for a position leg after entry + exit taker fees."""
    gross = (exit_px - entry) * qty if side == "LONG" else (entry - exit_px) * qty
    fees = (entry + exit_px) * qty * TAKER_FEE_RATE
    return gross - fees


def update_open_trades(rows: list, data_ex, latest_dfs: dict, now: datetime):
    """
    Replays all 15m candles since each trade opened (within last 120 bars)
    and settles SL_HIT, TP1_HIT -> TP2_HIT / TP1_BE, plus computes live unrealized PnL.
    """
    open_positions = []
    changed = False

    for row in rows:
        res = (row.get("Result") or "").strip().upper()
        if res not in OPEN_RESULTS:
            continue

        sym = row["Symbol"]
        side = (row.get("Side") or "LONG").upper()
        entry = _safe_float(row["Entry"])
        sl = _safe_float(row["SL"])
        tp1 = _safe_float(row["TP1"])
        tp2 = _safe_float(row["TP2"])
        qty = _safe_float(row["Qty"])
        open_dt = _parse_iso(row["TimeUTC"])
        if entry <= 0 or qty <= 0 or sl <= 0:
            continue

        # Get 15m candles (reuse cached scan df if present)
        df = latest_dfs.get(sym)
        if df is None:
            try:
                df = fetch_candles(data_ex, sym, LTF, limit=120, min_rows=10)
                latest_dfs[sym] = df
            except Exception as exc:
                print(f"  [WARN] Track {sym}: {exc}")
                continue

        if df is None or len(df) == 0:
            continue

        live_px = float(df["close"].iloc[-1])

        # Filter candles at/after trade open timestamp
        candles = df
        if open_dt is not None:
            after = df[df["dt"] >= open_dt - timedelta(minutes=15)]
            if len(after) > 0:
                candles = after

        half_qty = qty * 0.5
        tp1_hit = (res == "TP1_HIT")
        closed_state = None
        exit_px = None
        exit_ts = None
        realized_pnl = _safe_float(row["PnLUSD"], 0.0) if tp1_hit else 0.0

        for _, bar in candles.iterrows():
            hi = float(bar["high"])
            lo = float(bar["low"])
            bt = bar["dt"].isoformat()

            if not tp1_hit:
                # Conservative check: if SL and TP hit in same candle, SL counts first
                sl_touched = (lo <= sl) if side == "LONG" else (hi >= sl)
                tp1_touched = (hi >= tp1) if side == "LONG" else (lo <= tp1)
                tp2_touched = (hi >= tp2) if side == "LONG" else (lo <= tp2)

                if sl_touched:
                    fill = sl * (1 - SLIPPAGE_RATE if side == "LONG" else 1 + SLIPPAGE_RATE)
                    realized_pnl = _calc_leg_pnl(side, entry, fill, qty)
                    closed_state = "SL_HIT"
                    exit_px = fill
                    exit_ts = bt
                    break
                if tp2_touched:
                    p1 = _calc_leg_pnl(side, entry, tp1, half_qty)
                    p2 = _calc_leg_pnl(side, entry, tp2, half_qty)
                    realized_pnl = p1 + p2
                    closed_state = "TP2_HIT"
                    exit_px = (tp1 + tp2) * 0.5
                    exit_ts = bt
                    break
                if tp1_touched:
                    tp1_hit = True
                    realized_pnl = _calc_leg_pnl(side, entry, tp1, half_qty)
                    row["Result"] = "TP1_HIT"
                    row["PnLUSD"] = str(round(realized_pnl, 2))
                    row["PnLPct"] = str(round((realized_pnl / STARTING_EQUITY) * 100, 3))
                    changed = True
            else:
                # Runner active (SL moved to Break-Even / Entry!)
                be_touched = (lo <= entry) if side == "LONG" else (hi >= entry)
                tp2_touched = (hi >= tp2) if side == "LONG" else (lo <= tp2)
                if be_touched:
                    p2 = _calc_leg_pnl(side, entry, entry, half_qty)
                    realized_pnl = _calc_leg_pnl(side, entry, tp1, half_qty) + p2
                    closed_state = "TP1_BE"
                    exit_px = (tp1 + entry) * 0.5
                    exit_ts = bt
                    break
                if tp2_touched:
                    p2 = _calc_leg_pnl(side, entry, tp2, half_qty)
                    realized_pnl = _calc_leg_pnl(side, entry, tp1, half_qty) + p2
                    closed_state = "TP2_HIT"
                    exit_px = (tp1 + tp2) * 0.5
                    exit_ts = bt
                    break

        if closed_state:
            row["Result"] = closed_state
            row["ExitPrice"] = str(_fmt_px(exit_px))
            row["ExitTimeUTC"] = exit_ts or now.isoformat()
            row["PnLUSD"] = str(round(realized_pnl, 2))
            row["PnLPct"] = str(round((realized_pnl / STARTING_EQUITY) * 100, 3))
            changed = True
            print(f"  [TRADE CLOSED] {sym} {side} -> {closed_state} | PnL: ${realized_pnl:+.2f}")
        else:
            rem_qty = half_qty if tp1_hit else qty
            unreal = _calc_leg_pnl(side, entry, live_px, rem_qty)
            open_positions.append({
                "symbol": sym,
                "side": side,
                "status": "TP1_HIT" if tp1_hit else "SIGNAL_OPENED",
                "entry": _fmt_px(entry),
                "live_price": _fmt_px(live_px),
                "sl": _fmt_px(entry if tp1_hit else sl),
                "tp1": _fmt_px(tp1),
                "tp2": _fmt_px(tp2),
                "realized_partial_usd": round(realized_pnl, 2) if tp1_hit else 0.0,
                "unrealized_pnl_usd": round(unreal, 2),
                "total_est_pnl_usd": round((realized_pnl if tp1_hit else 0.0) + unreal, 2),
            })

    return open_positions, changed


def compute_portfolio_summary(rows: list, open_positions: list, now: datetime) -> dict:
    realized_pnl = 0.0
    gross_wins = 0.0
    gross_losses = 0.0
    total_fees = 0.0
    wins = 0
    losses = 0
    closed_trades = 0
    daily_pnl = 0.0
    weekly_pnl = 0.0

    today_str = now.date().isoformat()
    week_ago = now - timedelta(days=7)

    for r in rows:
        res = (r.get("Result") or "").strip().upper()
        total_fees += _safe_float(r.get("FeesEst"), 0.0)
        pnl = _safe_float(r.get("PnLUSD"), 0.0)

        if res in WIN_RESULTS or res in LOSS_RESULTS:
            closed_trades += 1
            realized_pnl += pnl
            if pnl > 0:
                wins += 1
                gross_wins += pnl
            else:
                losses += 1
                gross_losses += abs(pnl)
            exit_dt = _parse_iso(r.get("ExitTimeUTC") or r.get("TimeUTC"))
            if exit_dt:
                if exit_dt.date().isoformat() == today_str:
                    daily_pnl += pnl
                if exit_dt >= week_ago:
                    weekly_pnl += pnl
        elif res == "TP1_HIT":
            # Partial profit already locked in
            realized_pnl += pnl
            gross_wins += max(0.0, pnl)
            open_dt = _parse_iso(r.get("TimeUTC"))
            if open_dt and open_dt.date().isoformat() == today_str:
                daily_pnl += pnl
            if open_dt and open_dt >= week_ago:
                weekly_pnl += pnl

    unrealized_pnl = sum(p.get("unrealized_pnl_usd", 0.0) for p in open_positions)
    net_pnl = realized_pnl + unrealized_pnl
    equity = STARTING_EQUITY + net_pnl
    win_rate = (wins / closed_trades * 100.0) if closed_trades > 0 else 0.0
    pf = (gross_wins / gross_losses) if gross_losses > 0 else (gross_wins if gross_wins > 0 else 0.0)

    return {
        "starting_equity": round(STARTING_EQUITY, 2),
        "current_equity": round(equity, 2),
        "realized_pnl_usd": round(realized_pnl, 2),
        "unrealized_pnl_usd": round(unrealized_pnl, 2),
        "net_pnl_usd": round(net_pnl, 2),
        "total_fees_usd": round(total_fees, 2),
        "total_trades": len(rows),
        "open_trades": len(open_positions),
        "closed_trades": closed_trades,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(win_rate, 1),
        "profit_factor": round(pf, 2),
        "daily_pnl_pct": round((daily_pnl / STARTING_EQUITY) * 100.0, 2),
        "weekly_pnl_pct": round((weekly_pnl / STARTING_EQUITY) * 100.0, 2),
    }


def calculate_size(equity: float, entry: float, sl: float) -> float:
    sl_dist = abs(entry - sl)
    if sl_dist <= 0:
        return 0.0
    risk_usd = equity * (RISK_PCT / 100.0)
    raw_qty = risk_usd / sl_dist
    max_qty = (equity * MAX_LEVERAGE) / entry
    return round(min(raw_qty, max_qty), 5)


def scan_one_symbol(data_ex, sym: str):
    try:
        ltf_df = fetch_candles(data_ex, sym, LTF, limit=120)
        htf_df = fetch_candles(data_ex, sym, HTF, limit=120)
        sig, st = analyze_symbol(sym, ltf_df, htf_df)
        return sig, st, ltf_df
    except Exception as exc:
        return None, {"symbol": sym, "reason": f"skipped: {str(exc)[:80]}", "long_score": 0, "short_score": 0}, None


# ==============================================================================
# MAIN RUNNER
# ==============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="Single scan (for GitHub Actions)")
    args = parser.parse_args()

    ensure_csv()
    data_ex = create_data_exchange()

    while True:
        t0 = time.time()
        now = datetime.now(timezone.utc)
        today_str = now.date().isoformat()
        rows = load_trades()
        today_trades = sum(1 for r in rows if (r.get("TimeUTC") or "").startswith(today_str))

        symbols, uni_source = discover_top_symbols(MAX_COINS)
        print(f"[STRUCTUREBOT v3.3] Universe: {len(symbols)} coins ({uni_source}) | Open/Total: {len(rows)} | Today: {today_trades}/{MAX_TRADES_PER_DAY}")

        scan_results = []
        signals_found = []
        latest_dfs = {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=SCAN_WORKERS) as pool:
            futures = {pool.submit(scan_one_symbol, data_ex, sym): sym for sym in symbols}
            for fut in concurrent.futures.as_completed(futures):
                sig, st, ltf_df = fut.result()
                scan_results.append(st)
                if ltf_df is not None:
                    latest_dfs[st["symbol"]] = ltf_df
                if sig:
                    signals_found.append(sig)

        scan_results.sort(
            key=lambda x: max(x.get("long_score", 0), x.get("short_score", 0)),
            reverse=True,
        )
        valid_count = sum(1 for r in scan_results if "price" in r)

        # 1. Update all existing OPEN trades (SL / TP1 / TP2 / BE / Live Floating PnL)
        open_positions, csv_changed = update_open_trades(rows, data_ex, latest_dfs, now)

        # 2. Compute current equity for accurate position sizing
        portfolio_pre = compute_portfolio_summary(rows, open_positions, now)
        equity = max(100.0, portfolio_pre["current_equity"])

        # 3. Enforce Daily/Weekly Circuit Breakers + Same-Coin SL Cooldown
        daily_blocked = portfolio_pre["daily_pnl_pct"] <= -DAILY_LOSS_LIMIT_PCT
        weekly_blocked = portfolio_pre["weekly_pnl_pct"] <= -WEEKLY_LOSS_LIMIT_PCT
        cooldown_cutoff = now - timedelta(hours=COOLDOWN_HOURS_AFTER_SL)
        sl_cooldown_syms = set()
        for r in rows:
            if (r.get("Result") or "").strip().upper() == "SL_HIT":
                edt = _parse_iso(r.get("ExitTimeUTC") or r.get("TimeUTC"))
                if edt and edt >= cooldown_cutoff:
                    sl_cooldown_syms.add(r["Symbol"])

        taken = None
        if daily_blocked:
            print(f"[CIRCUIT BREAKER] Daily loss limit hit ({portfolio_pre['daily_pnl_pct']}% <= -{DAILY_LOSS_LIMIT_PCT}%). Skipping new entries today.")
        elif weekly_blocked:
            print(f"[CIRCUIT BREAKER] Weekly loss limit hit ({portfolio_pre['weekly_pnl_pct']}% <= -{WEEKLY_LOSS_LIMIT_PCT}%). Skipping new entries this week.")
        elif signals_found and today_trades < MAX_TRADES_PER_DAY:
            open_syms = {p["symbol"] for p in open_positions}
            blocked_syms = open_syms | sl_cooldown_syms
            candidates = [s for s in signals_found if s["symbol"] not in blocked_syms]
            if candidates:
                best = sorted(candidates, key=lambda x: x["score"], reverse=True)[0]
                entry = best["entry"] * (1 + SLIPPAGE_RATE if best["side"] == "LONG" else 1 - SLIPPAGE_RATE)
                sl = best["sl"]
                sl_dist = abs(entry - sl)
                qty = calculate_size(equity, entry, sl)
                if qty > 0 and sl_dist > 0:
                    tp1 = entry + sl_dist * TP1_RR if best["side"] == "LONG" else entry - sl_dist * TP1_RR
                    tp2 = entry + sl_dist * TP2_RR if best["side"] == "LONG" else entry - sl_dist * TP2_RR
                    fees_est = qty * entry * TAKER_FEE_RATE * 2
                    new_row = {
                        "TimeUTC": now.isoformat(),
                        "Symbol": best["symbol"],
                        "Side": best["side"],
                        "Setup": best["setup"],
                        "Score": str(best["score"]),
                        "RSI": str(best["rsi"]),
                        "RVOL": str(best["rvol"]),
                        "Entry": str(_fmt_px(entry)),
                        "SL": str(_fmt_px(sl)),
                        "TP1": str(_fmt_px(tp1)),
                        "TP2": str(_fmt_px(tp2)),
                        "Qty": str(qty),
                        "FeesEst": str(round(fees_est, 4)),
                        "Result": "SIGNAL_OPENED",
                        "ExitPrice": "",
                        "ExitTimeUTC": "",
                        "PnLUSD": "",
                        "PnLPct": "",
                    }
                    rows.append(new_row)
                    csv_changed = True
                    today_trades += 1
                    open_positions.append({
                        "symbol": best["symbol"],
                        "side": best["side"],
                        "status": "SIGNAL_OPENED",
                        "entry": _fmt_px(entry),
                        "live_price": _fmt_px(entry),
                        "sl": _fmt_px(sl),
                        "tp1": _fmt_px(tp1),
                        "tp2": _fmt_px(tp2),
                        "realized_partial_usd": 0.0,
                        "unrealized_pnl_usd": round(-fees_est * 0.5, 2),
                        "total_est_pnl_usd": round(-fees_est * 0.5, 2),
                    })
                    taken = f"{best['side']} {best['symbol']} ({best['setup']}, score {best['score']})"
                    print(f"[TRADE LOGGED] {taken}")

        # Always save CSV if upgraded headers or any trade updated/added
        if csv_changed or True:
            save_trades(rows)

        portfolio = compute_portfolio_summary(rows, open_positions, now)
        elapsed = round(time.time() - t0, 1)

        STATUS_FILE.write_text(json.dumps({
            "version": "3.3",
            "last_run_utc": now.isoformat(),
            "elapsed_sec": elapsed,
            "universe_source": uni_source,
            "universe_size": len(symbols),
            "coins_scanned_ok": valid_count,
            "min_score": MIN_SCORE,
            "trades_today": today_trades,
            "max_trades_per_day": MAX_TRADES_PER_DAY,
            "last_signal_taken": taken,
            "portfolio": portfolio,
            "open_positions": open_positions,
            "top_10_coins": scan_results[:10],
        }, indent=2), encoding="utf-8")

        if args.once:
            print(
                f"[DONE v3.3] {valid_count}/{len(symbols)} coins in {elapsed}s | "
                f"Equity: ${portfolio['current_equity']} | Net PnL: ${portfolio['net_pnl_usd']:+.2f} | "
                f"Open: {portfolio['open_trades']} | W/L: {portfolio['wins']}/{portfolio['losses']}"
            )
            break
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
