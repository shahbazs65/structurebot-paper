"""
StructureBot v3 — Smart Auto-Discovery Multi-Coin Paper Trading Bot
Upgrades from v2:
  1. Auto-Discovery Universe (MAX_COINS = 25):
       - Dynamically fetches the live exchange ticker list on every run
       - Automatically includes newly listed high-volume coins (no manual edits!)
       - Excludes stablecoins, fiat pairs, and leveraged tokens (UP/DOWN/BULL/BEAR)
       - Always keeps core 5 (BTC, ETH, SOL, BNB, XRP) + top 20 by 24h volume
  2. Fast Parallel Scanning (ThreadPoolExecutor, 5 workers) — zero rate-limit issues
  3. Geo-Block-Proof Public Data Fallback (Binance.US -> Coinbase -> Kraken -> Binance.com)
  4. Same Strict Quality & Risk Controls:
       - MIN_SCORE = 60, MAX_TRADES_PER_DAY = 3, RISK_PCT = 1.0%, Isolated 5x cap
       - 4 Setups: Liquidity Sweep, 12-bar S/R Flip, EMA 20/50 Pullback, Vol Breakout
       - TP1 (1.8R) / TP2 (3.0R), Taker Fees (0.05%) & Slippage (0.02%)
  5. Cleaner bot_status.json:
       - Shows universe_size, universe_source, last_run_utc, trades_today
       - Sorts top 10 coins closest to entry (highest confluence score first)
"""

import argparse
import concurrent.futures
import csv
import json
import os
import time
import urllib.request
from datetime import datetime, timezone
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

AUTO_DISCOVER = True         # Automatically discovers top liquid coins every run
MAX_COINS = 25               # Fast, safe, zero rate-limit ban on free GitHub Actions
MIN_CANDLES = 100            # Skip brand-new launch hype coins until history builds
SCAN_WORKERS = 5             # Gentle parallel workers

LTF = "15m"
HTF = "1h"

STARTING_EQUITY = 1000.0
RISK_PCT = 1.0               # Fixed % risk per trade
MAX_LEVERAGE = 5             # Isolated margin leverage cap
SWING_LEN = 3                # Responsive major swing detection
ATR_LEN = 14
ZONE_BUF_MULT = 0.40
EQ_TOL_MULT = 0.30
SL_BUF_MULT = 0.30
TP1_RR = 1.8                 # 50% partial close
TP2_RR = 3.0                 # Remaining 50% runner
MIN_SCORE = 60               # Minimum confluence score (0-100) to take a trade

MAX_TRADES_PER_DAY = 3
TAKER_FEE_RATE = 0.0005      # 0.05%
SLIPPAGE_RATE = 0.0002       # 0.02%
POLL_SECONDS = 60
DRY_RUN = True               # Keep True for safe paper trading
LOG_FILE = Path("paper_trades_log.csv")
STATUS_FILE = Path("bot_status.json")


# ==============================================================================
# HELPERS & EXCHANGE SETUP
# ==============================================================================
def create_data_exchange() -> ccxt.binance:
    """Public Binance fallback for non-US environments."""
    return ccxt.binance({"enableRateLimit": True})


def _http_get_json(url: str, timeout: int = 12):
    req = urllib.request.Request(url, headers={"User-Agent": "StructureBot/3.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _is_valid_base(base: str) -> bool:
    b = base.upper()
    if not b or b in EXCLUDED_BASES:
        return False
    if any(b.endswith(suf) and len(b) > len(suf) + 1 for suf in LEVERAGED_SUFFIXES):
        return False
    return b.isalnum()


# ==============================================================================
# DYNAMIC AUTO-DISCOVERY UNIVERSE (TOP LIQUID COINS + AUTO NEW LISTINGS)
# ==============================================================================
def discover_top_symbols(max_coins: int = MAX_COINS):
    """
    Fetches live 24h volume rankings from US-friendly public APIs in 1-2 calls:
      1. Binance.US 24hr USDT ticker (best, single call, exact USDT volume)
      2. Kraken AssetPairs + Ticker (US-friendly fallback)
      3. Safe curated fallback list (25 major coins)
    Always keeps CORE_SYMBOLS first, then adds highest-volume discovered coins.
    """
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
                try:
                    qvol = float(item.get("quoteVolume") or 0.0)
                    last_px = float(item.get("lastPrice") or 0.0)
                except (TypeError, ValueError):
                    continue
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

    # 2. Coinbase Exchange public products fallback (no volume sort, alphabetical + core first)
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
                # Prefer known liquid majors from fallback list first, then newly listed ones
                for pair in FALLBACK_SYMBOLS + cb_pairs:
                    if pair in cb_pairs and pair not in seen:
                        selected.append(pair)
                        seen.add(pair)
                    if len(selected) >= max_coins:
                        break
                return selected, "coinbase"
    except Exception as exc:
        print(f"  [WARN] Auto-discovery coinbase failed: {exc}")

    # 3. Safe fallback list
    return FALLBACK_SYMBOLS[:max_coins], "fallback"


# ==============================================================================
# GEO-BLOCK-PROOF PUBLIC CANDLE FETCHER
# ==============================================================================
def fetch_candles(ex, symbol: str, timeframe: str, limit: int = 120) -> pd.DataFrame:
    """
    Tries in order:
      1. Binance.US (US-friendly, exact USDT pairs)
      2. Coinbase Exchange (US-friendly)
      3. Kraken public OHLC (US-friendly)
      4. Binance.com fallback (non-US servers)
    """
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
        if isinstance(raw, list) and len(raw) >= MIN_CANDLES:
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
        if isinstance(raw, list) and len(raw) >= MIN_CANDLES:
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
            if key and len(res[key]) >= MIN_CANDLES:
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
        if raw and len(raw) >= MIN_CANDLES:
            df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df["dt"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            df.attrs["source"] = "binance.com"
            return df
    except Exception as exc:
        errors.append(f"binance.com:{exc}")

    raise RuntimeError(" | ".join(errors) if errors else "insufficient_history")


# ==============================================================================
# PRO INDICATORS: ATR, EMA 20/50, RSI(14), RVOL, SWINGS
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
# CONFLUENCE SIGNAL ENGINE (4 SETUPS + SCORE 0-100)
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

    # HTF Bias combines Structure + EMA20/50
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

    # Setup 1: Liquidity Sweep (SSL / BSL)
    ssl_sweep = float(cur["low"]) < last_sl and price > last_sl and bull_candle
    bsl_sweep = float(cur["high"]) > last_sh and price < last_sh and bear_candle

    # Setup 2: Multi-Bar S/R Flip / Retest (12-bar breakout window)
    recent_closes = closed_ltf["close"].iloc[-13:-1].values
    broke_up = any(c > last_sh + buf for c in recent_closes)
    broke_dn = any(c < last_sl - buf for c in recent_closes)
    bull_flip = broke_up and float(cur["low"]) <= last_sh + buf and price > last_sh and bull_candle
    bear_flip = broke_dn and float(cur["high"]) >= last_sl - buf and price < last_sl and bear_candle

    # Setup 3: EMA 20/50 Trend Pullback
    bull_pullback = ema20 > ema50 and float(cur["low"]) <= ema20 + atr * 0.2 and price > ema20 and bull_candle and 42 <= rsi <= 68
    bear_pullback = ema20 < ema50 and float(cur["high"]) >= ema20 - atr * 0.2 and price < ema20 and bear_candle and 32 <= rsi <= 58

    # Setup 4: High-Volume Breakout (RVOL >= 1.15)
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
        "price": round(price, 6 if price < 1 else 4),
        "htf_bias": "BULL" if htf_bias == 1 else "BEAR" if htf_bias == -1 else "RANGE",
        "rsi": round(rsi, 1),
        "rvol": round(rvol, 2),
        "long_score": long_score,
        "short_score": short_score,
        "source": ltf_df.attrs.get("source", "unknown"),
        "reason": "scanning",
    }

    if long_score >= MIN_SCORE and long_score >= short_score and long_reasons:
        sl_dist = max(atr * 1.4, price * 0.004)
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
        sl_dist = max(atr * 1.4, price * 0.004)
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
# CSV LOGGER, STATUS HEARTBEAT & POSITION SIZING
# ==============================================================================
def ensure_csv():
    if not LOG_FILE.exists():
        with LOG_FILE.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "TimeUTC", "Symbol", "Side", "Setup", "Score", "RSI", "RVOL",
                "Entry", "SL", "TP1", "TP2", "Qty", "FeesEst", "Result"
            ])


def log_trade(row: list):
    with LOG_FILE.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


def count_today_trades() -> int:
    if not LOG_FILE.exists():
        return 0
    today_str = datetime.now(timezone.utc).date().isoformat()
    cnt = 0
    with LOG_FILE.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if (row.get("TimeUTC") or "").startswith(today_str):
                cnt += 1
    return cnt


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
        return analyze_symbol(sym, ltf_df, htf_df)
    except Exception as exc:
        return None, {"symbol": sym, "reason": f"skipped: {str(exc)[:80]}", "long_score": 0, "short_score": 0}


# ==============================================================================
# MAIN RUNNER
# ==============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="Single scan (for GitHub Actions)")
    args = parser.parse_args()

    ensure_csv()
    data_ex = create_data_exchange()
    equity = STARTING_EQUITY

    while True:
        t0 = time.time()
        now = datetime.now(timezone.utc)
        today_trades = count_today_trades()
        symbols, uni_source = discover_top_symbols(MAX_COINS)

        print(f"[STRUCTUREBOT v3] Universe: {len(symbols)} coins (source={uni_source}) | MIN_SCORE={MIN_SCORE} | DRY_RUN={DRY_RUN}")

        scan_results = []
        signals_found = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=SCAN_WORKERS) as pool:
            futures = {pool.submit(scan_one_symbol, data_ex, sym): sym for sym in symbols}
            for fut in concurrent.futures.as_completed(futures):
                sig, st = fut.result()
                scan_results.append(st)
                if sig:
                    signals_found.append(sig)

        # Sort by highest confluence score first so the best setups appear at the top
        scan_results.sort(
            key=lambda x: max(x.get("long_score", 0), x.get("short_score", 0)),
            reverse=True,
        )

        valid_count = sum(1 for r in scan_results if "price" in r)
        for st in scan_results[:10]:
            print(
                f"  {st['symbol']:10s} | ${str(st.get('price', 0)):>10s} | "
                f"{st.get('htf_bias', '?'):5s} | RSI {st.get('rsi', 0):4.1f} | "
                f"RVOL {st.get('rvol', 0):.2f} | L:{st.get('long_score', 0):3d} S:{st.get('short_score', 0):3d} | {st.get('reason')}"
            )

        # Pick highest-confluence signal if daily trade limit allows
        taken = None
        if signals_found and today_trades < MAX_TRADES_PER_DAY:
            best = sorted(signals_found, key=lambda x: x["score"], reverse=True)[0]
            entry = best["entry"] * (1 + SLIPPAGE_RATE if best["side"] == "LONG" else 1 - SLIPPAGE_RATE)
            sl = best["sl"]
            sl_dist = abs(entry - sl)
            qty = calculate_size(equity, entry, sl)
            if qty > 0 and sl_dist > 0:
                tp1 = entry + sl_dist * TP1_RR if best["side"] == "LONG" else entry - sl_dist * TP1_RR
                tp2 = entry + sl_dist * TP2_RR if best["side"] == "LONG" else entry - sl_dist * TP2_RR
                fees_est = qty * entry * TAKER_FEE_RATE * 2
                decimals = 6 if entry < 1 else 4
                log_trade([
                    now.isoformat(), best["symbol"], best["side"], best["setup"],
                    best["score"], best["rsi"], best["rvol"],
                    round(entry, decimals), round(sl, decimals), round(tp1, decimals), round(tp2, decimals),
                    qty, round(fees_est, 4), "SIGNAL_OPENED"
                ])
                taken = f"{best['side']} {best['symbol']} ({best['setup']}, score {best['score']})"
                print(f"[TRADE LOGGED] {taken}")

        elapsed = round(time.time() - t0, 1)
        STATUS_FILE.write_text(json.dumps({
            "version": "3.0",
            "last_run_utc": now.isoformat(),
            "elapsed_sec": elapsed,
            "universe_source": uni_source,
            "universe_size": len(symbols),
            "coins_scanned_ok": valid_count,
            "min_score": MIN_SCORE,
            "trades_today": today_trades + (1 if taken else 0),
            "max_trades_per_day": MAX_TRADES_PER_DAY,
            "last_signal_taken": taken,
            "top_10_coins": scan_results[:10],
        }, indent=2), encoding="utf-8")

        if args.once:
            print(f"[DONE] Scanned {valid_count}/{len(symbols)} coins in {elapsed}s -> bot_status.json")
            break
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
