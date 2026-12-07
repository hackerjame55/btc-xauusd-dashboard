"""Market data service with multi-source fallback, pure-Python 4h resampling, and TTL caching."""

from __future__ import annotations

import csv
import io
import logging
import math
import threading
import time
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import requests

from app.config import (
    ASSET_META,
    HTTP_HEADERS,
    HTTP_TIMEOUT_SECONDS,
    SUPPORTED_SYMBOLS,
    SUPPORTED_TIMEFRAMES,
    TTL_OHLCV,
    TTL_TICKER,
)

logger = logging.getLogger(__name__)

_INTERVAL_SECONDS: dict[str, int] = {
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}

# Deterministic synthetic baseline anchors so fallback ticker & multi-TF candles align cleanly
_SYNTHETIC_PARAMS: dict[str, dict[str, Any]] = {
    "BTC": {
        "seed": 4201,
        "anchor_price": 91850.0,
        "daily_vol": 0.028,
        "drift": 0.0005,
        "base_volume": 28500.0,
    },
    "XAUUSD": {
        "seed": 7901,
        "anchor_price": 2745.0,
        "daily_vol": 0.0095,
        "drift": 0.00035,
        "base_volume": 165000.0,
    },
}


class TTLCache:
    """Thread-safe in-memory TTL cache with hit/miss telemetry."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._store: dict[str, tuple[float, float, Any]] = {}
        self._hits: int = 0
        self._misses: int = 0

    def get(self, key: str) -> tuple[bool, Any]:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return False, None
            expires_at, _created_at, value = entry
            if now >= expires_at:
                self._store.pop(key, None)
                self._misses += 1
                return False, None
            self._hits += 1
            return True, value

    def set(self, key: str, value: Any, ttl: float) -> None:
        now = time.monotonic()
        with self._lock:
            self._store[key] = (now + max(1.0, float(ttl)), now, value)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def stats(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            expired = [k for k, (exp, _, _) in self._store.items() if now >= exp]
            for k in expired:
                self._store.pop(k, None)
            entries_info = {
                k: {
                    "age_seconds": round(now - created, 1),
                    "ttl_remaining_seconds": round(max(0.0, exp - now), 1),
                }
                for k, (exp, created, _) in self._store.items()
            }
            return {
                "active_entries": len(self._store),
                "hits": self._hits,
                "misses": self._misses,
                "keys": list(self._store.keys()),
                "entries": entries_info,
            }


_CACHE = TTLCache()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_cache_stats() -> dict[str, Any]:
    """Return thread-safe cache statistics."""
    return _CACHE.stats()


def clear_market_cache() -> None:
    """Clear in-memory market data cache (useful for tests)."""
    _CACHE.clear()


def _validate_symbol(symbol: str) -> str:
    sym = (symbol or "").strip().upper()
    if sym not in SUPPORTED_SYMBOLS:
        raise ValueError(f"Unsupported symbol '{symbol}'. Expected one of {SUPPORTED_SYMBOLS}.")
    return sym


def _validate_interval(interval: str) -> str:
    iv = (interval or "").strip().lower()
    if iv not in SUPPORTED_TIMEFRAMES:
        raise ValueError(
            f"Unsupported interval '{interval}'. Expected one of {SUPPORTED_TIMEFRAMES}."
        )
    return iv


def _to_finite_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


def _clean_candles(raw_candles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate, deduplicate, and sort OHLCV candle dicts ascending by UTC unix seconds."""
    if not raw_candles:
        return []

    by_time: dict[int, dict[str, Any]] = {}
    for row in raw_candles:
        if not isinstance(row, dict):
            continue
        t_val = _to_finite_float(row.get("time"))
        o_val = _to_finite_float(row.get("open"))
        h_val = _to_finite_float(row.get("high"))
        l_val = _to_finite_float(row.get("low"))
        c_val = _to_finite_float(row.get("close"))
        v_val = _to_finite_float(row.get("volume"))

        if t_val is None or o_val is None or h_val is None or l_val is None or c_val is None:
            continue
        if o_val <= 0.0 or h_val <= 0.0 or l_val <= 0.0 or c_val <= 0.0:
            continue

        ts = int(t_val)
        if ts <= 0:
            continue

        high_fixed = max(h_val, o_val, c_val)
        low_fixed = min(l_val, o_val, c_val)
        vol_fixed = max(0.0, v_val) if v_val is not None else 0.0

        by_time[ts] = {
            "time": ts,
            "open": float(o_val),
            "high": float(high_fixed),
            "low": float(low_fixed),
            "close": float(c_val),
            "volume": float(vol_fixed),
        }

    return [by_time[ts] for ts in sorted(by_time.keys())]


def _resample_to_4h(candles_1h: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Resample 1-hour candles to 4-hour UTC buckets in pure Python."""
    cleaned = _clean_candles(candles_1h)
    if not cleaned:
        return []

    buckets: dict[int, dict[str, Any]] = {}
    for c in cleaned:
        bucket_ts = (c["time"] // 14400) * 14400
        existing = buckets.get(bucket_ts)
        if existing is None:
            buckets[bucket_ts] = {
                "time": bucket_ts,
                "open": c["open"],
                "high": c["high"],
                "low": c["low"],
                "close": c["close"],
                "volume": c["volume"],
            }
        else:
            if c["high"] > existing["high"]:
                existing["high"] = c["high"]
            if c["low"] < existing["low"]:
                existing["low"] = c["low"]
            existing["close"] = c["close"]
            existing["volume"] += c["volume"]

    return _clean_candles([buckets[ts] for ts in sorted(buckets.keys())])


_BINANCE_BASE_URLS: tuple[str, ...] = (
    "https://data-api.binance.vision",
    "https://api.binance.com",
)


def _binance_get(path: str, params: dict[str, Any], timeout: int = HTTP_TIMEOUT_SECONDS) -> requests.Response:
    """Call Binance public market data endpoints with US-cloud-safe mirror first."""
    last_exc: Optional[Exception] = None
    for base in _BINANCE_BASE_URLS:
        try:
            resp = requests.get(
                f"{base}{path}",
                params=params,
                headers=HTTP_HEADERS,
                timeout=timeout,
            )
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            logger.debug("Binance host %s%s failed: %s", base, path, exc)
    assert last_exc is not None
    raise last_exc


def _fetch_binance_klines(binance_symbol: str, interval: str, limit: int) -> list[dict[str, Any]]:
    """Fetch klines from Binance public REST API (cloud-safe mirror first)."""
    fetch_limit = max(120 if interval == "1d" else 60, min(int(limit), 1000))
    params = {
        "symbol": binance_symbol,
        "interval": interval,
        "limit": fetch_limit,
    }
    resp = _binance_get("/api/v3/klines", params=params, timeout=HTTP_TIMEOUT_SECONDS)
    rows = resp.json()
    if not isinstance(rows, list) or not rows:
        return []

    records: list[dict[str, Any]] = []
    for r in rows:
        if not isinstance(r, list) or len(r) < 6:
            continue
        records.append(
            {
                "time": int(r[0]) // 1000,
                "open": r[1],
                "high": r[2],
                "low": r[3],
                "close": r[4],
                "volume": r[5],
            }
        )
    return _clean_candles(records)


def _fetch_yahoo_chart(yahoo_symbol: str, interval: str, limit: int) -> list[dict[str, Any]]:
    """Fetch OHLCV from Yahoo Finance v8 Chart API (with pure-Python 1h->4h resampling)."""
    if interval == "1d":
        y_interval = "1d"
        y_range = "2y" if limit >= 250 else "1y"
    elif interval == "1h":
        y_interval = "60m"
        y_range = "30d"
    else:  # 4h
        y_interval = "60m"
        y_range = "60d"

    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_symbol}"
    params = {
        "interval": y_interval,
        "range": y_range,
        "includePrePost": "false",
    }
    resp = requests.get(
        url,
        params=params,
        headers=HTTP_HEADERS,
        timeout=HTTP_TIMEOUT_SECONDS,
    )
    resp.raise_for_status()
    payload = resp.json()

    results = (payload.get("chart") or {}).get("result") or []
    if not results:
        return []

    first = results[0]
    timestamps = first.get("timestamp") or []
    indicators = (first.get("indicators") or {}).get("quote") or []
    if not timestamps or not indicators:
        return []

    quote = indicators[0]
    opens = quote.get("open") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []
    volumes = quote.get("volume") or []

    n = min(len(timestamps), len(opens), len(highs), len(lows), len(closes))
    if n == 0:
        return []

    records: list[dict[str, Any]] = []
    for i in range(n):
        records.append(
            {
                "time": timestamps[i],
                "open": opens[i],
                "high": highs[i],
                "low": lows[i],
                "close": closes[i],
                "volume": volumes[i] if i < len(volumes) else 0.0,
            }
        )

    cleaned = _clean_candles(records)
    if interval == "4h":
        return _resample_to_4h(cleaned)
    return cleaned


def _fetch_stooq_daily(stooq_symbol: str) -> list[dict[str, Any]]:
    """Fetch daily OHLCV CSV from Stooq (free, no API key) using stdlib csv."""
    url = f"https://stooq.com/q/d/l/?s={stooq_symbol}&i=d"
    resp = requests.get(url, headers=HTTP_HEADERS, timeout=HTTP_TIMEOUT_SECONDS)
    resp.raise_for_status()
    text = resp.text.strip()
    if not text or "Date,Open,High,Low,Close" not in text:
        return []

    reader = csv.DictReader(io.StringIO(text))
    records: list[dict[str, Any]] = []
    for row in reader:
        date_str = (row.get("Date") or "").strip()
        if not date_str:
            continue
        try:
            dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        records.append(
            {
                "time": int(dt.timestamp()),
                "open": row.get("Open"),
                "high": row.get("High"),
                "low": row.get("Low"),
                "close": row.get("Close"),
                "volume": row.get("Volume") or 0.0,
            }
        )
    return _clean_candles(records)


def _generate_synthetic_ohlcv(symbol: str, interval: str, limit: int) -> list[dict[str, Any]]:
    """Generate deterministic, realistic OHLCV candles aligned across timeframes."""
    cfg = _SYNTHETIC_PARAMS[symbol]
    step_sec = _INTERVAL_SECONDS[interval]
    bars = max(limit, 365 if interval == "1d" else 200)

    tf_offset = {"1h": 11, "4h": 23, "1d": 0}[interval]
    rng = np.random.default_rng(cfg["seed"] + tf_offset)

    tf_scale = math.sqrt(step_sec / 86400.0)
    bar_vol = cfg["daily_vol"] * tf_scale
    bar_drift = cfg["drift"] * (step_sec / 86400.0)

    t_idx = np.arange(bars, dtype=np.float64)
    cycle = 0.35 * bar_vol * np.sin(2.0 * np.pi * t_idx / max(24.0, bars / 6.0))
    noise = rng.normal(loc=bar_drift, scale=bar_vol, size=bars)
    vol_cluster = 0.75 + 0.5 * np.abs(np.sin(2.0 * np.pi * t_idx / max(30.0, bars / 4.5)))
    log_returns = cycle + noise * vol_cluster

    raw_closes = np.exp(np.cumsum(log_returns))
    scale_factor = cfg["anchor_price"] / float(raw_closes[-1])
    closes = raw_closes * scale_factor

    opens = np.empty(bars, dtype=np.float64)
    opens[0] = closes[0] * (1.0 - float(rng.normal(0.0, bar_vol * 0.25)))
    opens[1:] = closes[:-1]

    wick_up = np.abs(rng.normal(0.0, bar_vol * 0.55, size=bars))
    wick_dn = np.abs(rng.normal(0.0, bar_vol * 0.55, size=bars))
    highs = np.maximum(opens, closes) * (1.0 + wick_up)
    lows = np.minimum(opens, closes) * np.maximum(0.85, 1.0 - wick_dn)

    rel_range = (highs - lows) / np.maximum(closes, 1e-9)
    mean_range = float(np.mean(rel_range)) or 0.01
    tf_vol_mult = step_sec / 86400.0
    volumes = (
        cfg["base_volume"]
        * tf_vol_mult
        * (0.65 + 0.75 * (rel_range / mean_range))
        * rng.uniform(0.8, 1.25, size=bars)
    )

    now_ts = int(time.time())
    end_ts = (now_ts // step_sec) * step_sec
    decimals = int(ASSET_META[symbol]["decimals"])

    records: list[dict[str, Any]] = []
    for i in range(bars):
        ts = end_ts - (bars - 1 - i) * step_sec
        records.append(
            {
                "time": int(ts),
                "open": round(float(opens[i]), decimals),
                "high": round(float(highs[i]), decimals),
                "low": round(float(lows[i]), decimals),
                "close": round(float(closes[i]), decimals),
                "volume": round(float(volumes[i]), 2),
            }
        )
    return _clean_candles(records)


def get_ohlcv(
    symbol: str,
    interval: str = "1d",
    limit: int = 365,
    force_refresh: bool = False,
) -> tuple[list[dict[str, Any]], str, bool]:
    """Fetch OHLCV candles for BTC or XAUUSD with fallback chain and TTL cache.

    Returns:
        tuple[list[dict[str, Any]], str, bool]: (candles, source_name, is_fallback)
        Each candle has keys: time (int UTC unix sec), open, high, low, close, volume (float).
    """
    sym = _validate_symbol(symbol)
    iv = _validate_interval(interval)
    req_limit = max(30, int(limit))
    fetch_limit = min(730, max(req_limit, 500)) if (iv == "1d" and req_limit >= 365) else req_limit
    min_rows = 120 if iv == "1d" else 24

    cache_key = f"ohlcv:{sym}:{iv}:{req_limit}"
    if not force_refresh:
        hit, cached = _CACHE.get(cache_key)
        if hit:
            cached_candles, cached_source, cached_fallback = cached
            return [dict(c) for c in cached_candles], cached_source, cached_fallback

    candles: list[dict[str, Any]] = []
    source_name = ""
    is_fallback = False

    if sym == "BTC":
        sources = [
            ("Binance (BTCUSDT)", lambda: _fetch_binance_klines("BTCUSDT", iv, fetch_limit)),
            ("Yahoo Finance (BTC-USD)", lambda: _fetch_yahoo_chart("BTC-USD", iv, fetch_limit)),
        ]
    else:  # XAUUSD
        sources = [
            ("Yahoo Finance (GC=F)", lambda: _fetch_yahoo_chart("GC=F", iv, fetch_limit)),
        ]
        if iv == "1d":
            sources.append(("Stooq (XAUUSD)", lambda: _fetch_stooq_daily("xauusd")))
        sources.append(
            ("Binance (PAXGUSDT)", lambda: _fetch_binance_klines("PAXGUSDT", iv, fetch_limit))
        )

    for name, fetcher in sources:
        try:
            candidate = fetcher()
            if candidate and len(candidate) >= min_rows:
                candles = candidate[-req_limit:]
                source_name = name
                is_fallback = False
                break
        except Exception as exc:
            logger.debug("OHLCV source %s failed for %s (%s): %s", name, sym, iv, exc)

    if len(candles) < min_rows:
        synth_bars = max(req_limit, 365 if iv == "1d" else 200)
        candles = _generate_synthetic_ohlcv(sym, iv, synth_bars)[-req_limit:]
        source_name = f"Synthetic Fallback ({sym})"
        is_fallback = True

    _CACHE.set(cache_key, ([dict(c) for c in candles], source_name, is_fallback), TTL_OHLCV)
    return candles, source_name, is_fallback


def _fetch_binance_ticker(
    binance_symbol: str, symbol: str, source_label: str
) -> Optional[dict[str, Any]]:
    """Fetch 24h ticker snapshot from Binance public API (cloud-safe mirror first)."""
    resp = _binance_get(
        "/api/v3/ticker/24hr",
        params={"symbol": binance_symbol},
        timeout=HTTP_TIMEOUT_SECONDS,
    )
    data = resp.json()
    price = _to_finite_float(data.get("lastPrice"))
    if price is None or price <= 0.0:
        return None
    meta = ASSET_META[symbol]
    decimals = int(meta["decimals"])
    change = _to_finite_float(data.get("priceChange")) or 0.0
    change_pct = _to_finite_float(data.get("priceChangePercent")) or 0.0
    high_24h = _to_finite_float(data.get("highPrice")) or price
    low_24h = _to_finite_float(data.get("lowPrice")) or price
    volume_24h = _to_finite_float(data.get("volume")) or 0.0
    return {
        "symbol": symbol,
        "name": meta["name"],
        "pair": meta["pair"],
        "price": round(price, decimals),
        "change_24h": round(change, decimals),
        "change_24h_pct": round(change_pct, 2),
        "high_24h": round(max(high_24h, price), decimals),
        "low_24h": round(min(low_24h, price), decimals),
        "volume_24h": round(max(0.0, volume_24h), 2),
        "source": source_label,
        "is_fallback": False,
        "updated_at": _utc_now_iso(),
    }


def _fetch_yahoo_ticker(
    yahoo_symbol: str, symbol: str, source_label: str
) -> Optional[dict[str, Any]]:
    """Fetch latest quote snapshot from Yahoo Finance v8 Chart API."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_symbol}"
    resp = requests.get(
        url,
        params={"interval": "1d", "range": "5d", "includePrePost": "false"},
        headers=HTTP_HEADERS,
        timeout=HTTP_TIMEOUT_SECONDS,
    )
    resp.raise_for_status()
    payload = resp.json()
    results = (payload.get("chart") or {}).get("result") or []
    if not results:
        return None
    first = results[0]
    meta_y = first.get("meta") or {}
    price_f = _to_finite_float(meta_y.get("regularMarketPrice"))
    if price_f is None or price_f <= 0.0:
        return None

    prev_close = _to_finite_float(meta_y.get("chartPreviousClose")) or _to_finite_float(
        meta_y.get("previousClose")
    )
    quotes = ((first.get("indicators") or {}).get("quote") or [{}])[0]
    closes = [c for c in (_to_finite_float(x) for x in (quotes.get("close") or [])) if c is not None]
    if len(closes) >= 2:
        prev_close = closes[-2]
    prev_f = prev_close if (prev_close is not None and prev_close > 0.0) else price_f

    change = price_f - prev_f
    change_pct = (change / prev_f * 100.0) if prev_f > 0.0 else 0.0

    high_24h = _to_finite_float(meta_y.get("regularMarketDayHigh"))
    low_24h = _to_finite_float(meta_y.get("regularMarketDayLow"))
    if high_24h is None:
        valid_h = [x for x in (_to_finite_float(v) for v in (quotes.get("high") or [])) if x is not None]
        high_24h = valid_h[-1] if valid_h else price_f
    if low_24h is None:
        valid_l = [x for x in (_to_finite_float(v) for v in (quotes.get("low") or [])) if x is not None]
        low_24h = valid_l[-1] if valid_l else price_f

    vol_24h = _to_finite_float(meta_y.get("regularMarketVolume"))
    if vol_24h is None:
        valid_v = [x for x in (_to_finite_float(v) for v in (quotes.get("volume") or [])) if x is not None]
        vol_24h = valid_v[-1] if valid_v else 0.0

    meta = ASSET_META[symbol]
    decimals = int(meta["decimals"])
    return {
        "symbol": symbol,
        "name": meta["name"],
        "pair": meta["pair"],
        "price": round(price_f, decimals),
        "change_24h": round(change, decimals),
        "change_24h_pct": round(change_pct, 2),
        "high_24h": round(max(high_24h, price_f), decimals),
        "low_24h": round(min(low_24h, price_f), decimals),
        "volume_24h": round(max(0.0, vol_24h), 2),
        "source": source_label,
        "is_fallback": False,
        "updated_at": _utc_now_iso(),
    }


def _derive_ticker_from_ohlcv(symbol: str, force_refresh: bool = False) -> dict[str, Any]:
    """Derive a consistent ticker snapshot from 1h (or 1d) OHLCV candles."""
    meta = ASSET_META[symbol]
    decimals = int(meta["decimals"])

    candles, source, is_fallback = get_ohlcv(
        symbol, interval="1h", limit=48, force_refresh=force_refresh
    )
    if len(candles) < 2:
        candles, source, is_fallback = get_ohlcv(
            symbol, interval="1d", limit=150, force_refresh=force_refresh
        )

    last = candles[-1]
    price = float(last["close"])
    window = candles[-24:] if len(candles) >= 24 else candles
    prev_close = float(window[0]["open"]) if len(window) >= 2 else float(last["open"])
    if prev_close <= 0.0:
        prev_close = price

    change = price - prev_close
    change_pct = (change / prev_close * 100.0) if prev_close > 0.0 else 0.0
    high_24h = max(float(c["high"]) for c in window)
    low_24h = min(float(c["low"]) for c in window)
    volume_24h = sum(float(c["volume"]) for c in window)

    return {
        "symbol": symbol,
        "name": meta["name"],
        "pair": meta["pair"],
        "price": round(price, decimals),
        "change_24h": round(change, decimals),
        "change_24h_pct": round(change_pct, 2),
        "high_24h": round(high_24h, decimals),
        "low_24h": round(low_24h, decimals),
        "volume_24h": round(volume_24h, 2),
        "source": source,
        "is_fallback": is_fallback,
        "updated_at": _utc_now_iso(),
    }


def get_ticker(symbol: str, force_refresh: bool = False) -> dict[str, Any]:
    """Fetch 24h ticker snapshot for BTC or XAUUSD with fallback chain and TTL cache."""
    sym = _validate_symbol(symbol)
    cache_key = f"ticker:{sym}"

    if not force_refresh:
        hit, cached = _CACHE.get(cache_key)
        if hit:
            return dict(cached)

    ticker: Optional[dict[str, Any]] = None

    if sym == "BTC":
        fetchers = [
            lambda: _fetch_binance_ticker("BTCUSDT", "BTC", "Binance (BTCUSDT)"),
            lambda: _fetch_yahoo_ticker("BTC-USD", "BTC", "Yahoo Finance (BTC-USD)"),
        ]
    else:  # XAUUSD
        fetchers = [
            lambda: _fetch_yahoo_ticker("GC=F", "XAUUSD", "Yahoo Finance (GC=F)"),
            lambda: _fetch_binance_ticker("PAXGUSDT", "XAUUSD", "Binance (PAXGUSDT)"),
        ]

    for fn in fetchers:
        try:
            result = fn()
            if result is not None:
                ticker = result
                break
        except Exception as exc:
            logger.debug("Ticker source failed for %s: %s", sym, exc)

    if ticker is None:
        ticker = _derive_ticker_from_ohlcv(sym, force_refresh=force_refresh)

    _CACHE.set(cache_key, dict(ticker), TTL_TICKER)
    return ticker


def _fetch_binance_order_flow(binance_symbol: str) -> tuple[Optional[float], Optional[float]]:
    """Fetch live Taker Buy % (last 100 trades) and top-20 Order Book Bid % from Binance."""
    taker_buy_pct: Optional[float] = None
    orderbook_bid_pct: Optional[float] = None

    try:
        r_trades = _binance_get(
            "/api/v3/trades",
            params={"symbol": binance_symbol, "limit": 100},
            timeout=3,
        )
        trades = r_trades.json()
        if isinstance(trades, list) and trades:
            buy_quote = 0.0
            total_quote = 0.0
            for tr in trades:
                if not isinstance(tr, dict):
                    continue
                q = _to_finite_float(tr.get("quoteQty"))
                if q is None:
                    p = _to_finite_float(tr.get("price")) or 0.0
                    qty = _to_finite_float(tr.get("qty")) or 0.0
                    q = p * qty
                if q <= 0.0:
                    continue
                total_quote += q
                # isBuyerMaker == False means buyer crossed the spread (aggressive market buy)
                if not bool(tr.get("isBuyerMaker", False)):
                    buy_quote += q
            if total_quote > 0.0:
                taker_buy_pct = round(max(0.0, min(100.0, (buy_quote / total_quote) * 100.0)), 1)
    except Exception as exc:
        logger.debug("Binance trades flow failed for %s: %s", binance_symbol, exc)

    try:
        r_depth = _binance_get(
            "/api/v3/depth",
            params={"symbol": binance_symbol, "limit": 20},
            timeout=3,
        )
        depth = r_depth.json()
        if isinstance(depth, dict):
            bids = depth.get("bids") or []
            asks = depth.get("asks") or []
            bid_val = sum(
                (_to_finite_float(b[0]) or 0.0) * (_to_finite_float(b[1]) or 0.0)
                for b in bids
                if isinstance(b, list) and len(b) >= 2
            )
            ask_val = sum(
                (_to_finite_float(a[0]) or 0.0) * (_to_finite_float(a[1]) or 0.0)
                for a in asks
                if isinstance(a, list) and len(a) >= 2
            )
            if (bid_val + ask_val) > 0.0:
                orderbook_bid_pct = round(
                    max(0.0, min(100.0, (bid_val / (bid_val + ask_val)) * 100.0)), 1
                )
    except Exception as exc:
        logger.debug("Binance orderbook flow failed for %s: %s", binance_symbol, exc)

    return taker_buy_pct, orderbook_bid_pct


def _compute_rsi_14(closes: list[float]) -> float:
    """Compute 14-period RSI in [0, 100] cleanly without pandas."""
    if len(closes) < 3:
        return 50.0
    deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    period = min(14, len(deltas))
    gains = [max(0.0, d) for d in deltas[:period]]
    losses = [max(0.0, -d) for d in deltas[:period]]
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period

    for d in deltas[period:]:
        avg_gain = (avg_gain * (period - 1) + max(0.0, d)) / period
        avg_loss = (avg_loss * (period - 1) + max(0.0, -d)) / period

    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0.0 else 50.0
    rs = avg_gain / avg_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 1)


def get_buy_sell_pressure(symbol: str, force_refresh: bool = False) -> dict[str, Any]:
    """Compute real-time Buy/Sell Pressure (0-100%) from 1H candle flow, RSI, and live order flow."""
    sym = _validate_symbol(symbol)
    cache_key = f"pressure:{sym}"

    if not force_refresh:
        hit, cached = _CACHE.get(cache_key)
        if hit:
            return dict(cached)

    ticker = get_ticker(sym, force_refresh=force_refresh)
    candles, _, ohlcv_fallback = get_ohlcv(sym, interval="1h", limit=48, force_refresh=force_refresh)
    window = candles[-24:] if len(candles) >= 24 else candles
    n = len(window)

    # 1. Volume-weighted Close Location Value (CLV) buying pressure
    clv_num = 0.0
    clv_den = 0.0
    bull_vol = 0.0
    tot_vol = 0.0
    bull_body_w = 0.0
    tot_body_w = 0.0

    for idx, c in enumerate(window):
        o = float(c["open"])
        h = float(c["high"])
        l = float(c["low"])
        cl = float(c["close"])
        v = max(0.0, float(c.get("volume", 0.0)))
        recency_w = 0.5 + 0.5 * ((idx + 1) / max(1, n))

        rng = h - l
        clv_buy = (cl - l) / rng if rng > 1e-12 else (1.0 if cl > o else 0.0 if cl < o else 0.5)
        wt = recency_w * (v if v > 0.0 else 1.0)
        clv_num += wt * clv_buy
        clv_den += wt

        if v > 0.0:
            tot_vol += v * recency_w
            if cl > o:
                bull_vol += v * recency_w
            elif cl == o:
                bull_vol += 0.5 * v * recency_w

        body = abs(cl - o)
        if body > 0.0:
            tot_body_w += body * recency_w
            if cl > o:
                bull_body_w += body * recency_w

    candle_pressure_pct = round((clv_num / clv_den) * 100.0, 1) if clv_den > 0.0 else 50.0
    if tot_vol > 0.0:
        volume_buy_pct = round((bull_vol / tot_vol) * 100.0, 1)
    elif tot_body_w > 0.0:
        volume_buy_pct = round((bull_body_w / tot_body_w) * 100.0, 1)
    else:
        volume_buy_pct = 50.0

    closes = [float(c["close"]) for c in candles]
    rsi_1h = _compute_rsi_14(closes)

    # 2. Optional live Binance Order Flow (skip if already in offline fallback mode)
    taker_buy_pct: Optional[float] = None
    orderbook_bid_pct: Optional[float] = None
    if not ticker.get("is_fallback") and not ohlcv_fallback:
        binance_sym = "BTCUSDT" if sym == "BTC" else "PAXGUSDT"
        taker_buy_pct, orderbook_bid_pct = _fetch_binance_order_flow(binance_sym)

    # 3. Blend components cleanly into Buy % vs Sell %
    if taker_buy_pct is not None and orderbook_bid_pct is not None:
        raw_buy = (
            0.30 * taker_buy_pct
            + 0.20 * orderbook_bid_pct
            + 0.25 * candle_pressure_pct
            + 0.15 * volume_buy_pct
            + 0.10 * rsi_1h
        )
        mode = "Live Order Flow + 1H Candles"
    elif taker_buy_pct is not None:
        raw_buy = (
            0.35 * taker_buy_pct
            + 0.30 * candle_pressure_pct
            + 0.20 * volume_buy_pct
            + 0.15 * rsi_1h
        )
        mode = "Live Taker Flow + 1H Candles"
    else:
        raw_buy = 0.45 * candle_pressure_pct + 0.30 * volume_buy_pct + 0.25 * rsi_1h
        mode = "1H Candle Flow"

    buy_pct = round(max(5.0, min(95.0, raw_buy)), 1)
    sell_pct = round(100.0 - buy_pct, 1)
    net_score = round((buy_pct - 50.0) * 2.0, 1)

    if buy_pct >= 65.0:
        status, status_th = "Strong Buy", "แรงซื้อคุมตลาด"
    elif buy_pct >= 55.0:
        status, status_th = "Buy Bias", "ฝั่งซื้อได้เปรียบ"
    elif buy_pct > 45.0:
        status, status_th = "Balanced", "สมดุล / รอเลือกทาง"
    elif buy_pct > 35.0:
        status, status_th = "Sell Bias", "ฝั่งขายได้เปรียบ"
    else:
        status, status_th = "Strong Sell", "แรงขายคุมตลาด"

    payload: dict[str, Any] = {
        "symbol": sym,
        "pair": ASSET_META[sym]["pair"],
        "price": float(ticker["price"]),
        "change_24h_pct": float(ticker["change_24h_pct"]),
        "buy_pct": buy_pct,
        "sell_pct": sell_pct,
        "net_score": net_score,
        "status": status,
        "status_th": status_th,
        "components": {
            "candle_pressure_pct": candle_pressure_pct,
            "volume_buy_pct": volume_buy_pct,
            "rsi_1h": rsi_1h,
            "taker_buy_pct": taker_buy_pct,
            "orderbook_bid_pct": orderbook_bid_pct,
        },
        "mode": mode,
        "updated_at": _utc_now_iso(),
    }

    _CACHE.set(cache_key, dict(payload), TTL_TICKER)
    return payload
