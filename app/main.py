"""FastAPI application for the BTC & XAUUSD Market Intelligence Dashboard."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import SUPPORTED_SYMBOLS, SUPPORTED_TIMEFRAMES, TTL_FORECAST
from app.services import forecaster, market_data, news_service, support_resistance

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

VALID_NEWS_ASSETS = ("ALL", "BTC", "XAUUSD", "MACRO", "FOREXFACTORY")
VALID_CALENDAR_IMPACTS = ("ALL", "HIGH", "MEDIUM", "LOW")
VALID_NEWS_SENTIMENTS = {
    "all": "ALL",
    "bullish": "Bullish",
    "bearish": "Bearish",
    "neutral": "Neutral",
}

DEFAULT_NEWS_SENTIMENT = {
    "score": 0.0,
    "label": "Neutral",
    "bullish": 0,
    "bearish": 0,
    "neutral": 0,
    "total": 0,
}

app = FastAPI(
    title="BTC & XAUUSD Market Intelligence Dashboard",
    description=(
        "Real-time market overview, interactive candlestick charts, multi-method "
        "Support & Resistance analysis, 1-day ML forecasting (LightGBM + Ridge + HMM), "
        "and financial news sentiment hub for BTC/USD and XAU/USD."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR), check_dir=False), name="static")


# ---------------------------------------------------------------------------
# Thread-safe TTL Cache for Computed Analytics (S/R + 1D ML Forecast)
# ---------------------------------------------------------------------------

_analytics_cache: dict[str, dict[str, Any]] = {}
_analytics_lock = threading.Lock()
_symbol_locks: dict[str, threading.Lock] = {
    sym: threading.Lock() for sym in SUPPORTED_SYMBOLS
}
_analytics_stats = {"hits": 0, "misses": 0}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _get_symbol_lock(symbol: str) -> threading.Lock:
    with _analytics_lock:
        lock = _symbol_locks.get(symbol)
        if lock is None:
            lock = threading.Lock()
            _symbol_locks[symbol] = lock
        return lock


def clear_analytics_cache() -> None:
    """Clear the computed S/R & forecast cache (useful for tests/resets)."""
    with _analytics_lock:
        _analytics_cache.clear()
        _analytics_stats["hits"] = 0
        _analytics_stats["misses"] = 0


def _get_analytics_cache_stats() -> dict[str, Any]:
    now = time.monotonic()
    with _analytics_lock:
        active_symbols = [
            sym for sym, entry in _analytics_cache.items() if entry["expires_at"] > now
        ]
        return {
            "entries": len(_analytics_cache),
            "active_entries": len(active_symbols),
            "active_symbols": active_symbols,
            "hits": _analytics_stats["hits"],
            "misses": _analytics_stats["misses"],
            "ttl_seconds": TTL_FORECAST,
        }


def _sanitize_for_json(value: Any) -> Any:
    """Recursively convert numpy/scalar types and guard non-finite floats."""
    if isinstance(value, dict):
        return {str(k): _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(v) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if hasattr(value, "item") and callable(value.item):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return 0.0
        return value
    return value


def _resolve_price(
    ticker: dict[str, Any] | None, daily_candles: list[dict[str, Any]] | None = None
) -> float:
    if ticker:
        raw_price = ticker.get("price")
        if raw_price is not None:
            try:
                price = float(raw_price)
                if math.isfinite(price) and price > 0:
                    return price
            except (TypeError, ValueError):
                pass
    if daily_candles:
        try:
            price = float(daily_candles[-1]["close"])
            if math.isfinite(price) and price > 0:
                return price
        except (KeyError, TypeError, ValueError):
            pass
    return 0.0


def _get_or_compute_analytics(
    symbol: str,
    current_price: float | None = None,
    daily_candles: list[dict[str, Any]] | None = None,
    force_refresh: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return cached (support_resistance, forecast) or compute and cache for TTL_FORECAST."""
    now = time.monotonic()
    if not force_refresh:
        with _analytics_lock:
            cached = _analytics_cache.get(symbol)
            if cached is not None and cached["expires_at"] > now:
                _analytics_stats["hits"] += 1
                return cached["support_resistance"], cached["forecast"]

    sym_lock = _get_symbol_lock(symbol)
    with sym_lock:
        # Double-check after acquiring per-symbol lock
        now = time.monotonic()
        if not force_refresh:
            with _analytics_lock:
                cached = _analytics_cache.get(symbol)
                if cached is not None and cached["expires_at"] > now:
                    _analytics_stats["hits"] += 1
                    return cached["support_resistance"], cached["forecast"]

        if daily_candles is None:
            daily_candles, _, _ = market_data.get_ohlcv(
                symbol, interval="1d", limit=500, force_refresh=force_refresh
            )

        price = current_price
        if price is None or not math.isfinite(price) or price <= 0:
            price = _resolve_price(None, daily_candles)

        sr_result = _sanitize_for_json(
            support_resistance.compute_support_resistance(daily_candles, price, symbol)
        )
        forecast_result = _sanitize_for_json(
            forecaster.generate_1d_forecast(daily_candles, price, symbol)
        )

        with _analytics_lock:
            _analytics_stats["misses"] += 1
            _analytics_cache[symbol] = {
                "support_resistance": sr_result,
                "forecast": forecast_result,
                "created_at": time.monotonic(),
                "expires_at": time.monotonic() + TTL_FORECAST,
            }

        return sr_result, forecast_result


def _normalize_candles(raw_candles: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Return strictly ascending, deduplicated, JSON-safe OHLCV candle dicts."""
    if not raw_candles:
        return []

    by_time: dict[int, dict[str, Any]] = {}
    for row in raw_candles:
        try:
            t = int(row["time"])
            o = float(row["open"])
            h = float(row["high"])
            l = float(row["low"])
            c = float(row["close"])
            v = float(row.get("volume", 0.0))
        except (KeyError, TypeError, ValueError):
            continue
        if not (
            math.isfinite(o)
            and math.isfinite(h)
            and math.isfinite(l)
            and math.isfinite(c)
            and math.isfinite(v)
        ):
            continue
        by_time[t] = {
            "time": t,
            "open": round(o, 4),
            "high": round(h, 4),
            "low": round(l, 4),
            "close": round(c, 4),
            "volume": round(max(v, 0.0), 4),
        }

    return [by_time[t] for t in sorted(by_time)]


def _trim_ema_series(
    ema_series: dict[str, list[dict[str, Any]]], min_time: int | None
) -> dict[str, list[dict[str, Any]]]:
    if min_time is None:
        return _sanitize_for_json(ema_series)
    trimmed: dict[str, list[dict[str, Any]]] = {}
    for key, points in ema_series.items():
        trimmed[key] = [
            {"time": int(p["time"]), "value": float(p["value"])}
            for p in points
            if int(p["time"]) >= min_time
            and p.get("value") is not None
            and math.isfinite(float(p["value"]))
        ]
    return trimmed


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
def serve_index():
    """Serve the Dark Trading Terminal dashboard or a fallback JSON status."""
    index_path = STATIC_DIR / "index.html"
    if index_path.is_file():
        return FileResponse(index_path)
    return JSONResponse(
        content={
            "status": "ok",
            "title": app.title,
            "message": "Frontend static/index.html not found. API endpoints are available.",
            "endpoints": [
                "/api/health",
                "/api/overview",
                "/api/asset/BTC?timeframe=1d",
                "/api/asset/XAUUSD?timeframe=1d",
                "/api/news",
            ],
            "docs": "/docs",
        }
    )


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Return service health, UTC timestamp, and cache statistics."""
    return {
        "status": "ok",
        "timestamp": _utc_now_iso(),
        "cache": {
            "market_data": _sanitize_for_json(market_data.get_cache_stats()),
            "analytics": _get_analytics_cache_stats(),
        },
    }


@app.get("/api/overview")
def get_overview(force: bool = Query(default=False)) -> dict[str, Any]:
    """Concurrently fetch BTC & XAUUSD overview cards with S/R, forecast, and sentiment."""
    with ThreadPoolExecutor(max_workers=3) as pool:
        news_future = pool.submit(
            news_service.get_news, "ALL", "ALL", force
        )
        ticker_futures = {
            sym: pool.submit(market_data.get_ticker, sym, force)
            for sym in SUPPORTED_SYMBOLS
        }

        tickers: dict[str, dict[str, Any]] = {}
        for sym, fut in ticker_futures.items():
            tickers[sym] = _sanitize_for_json(fut.result())

        analytics_futures = {
            sym: pool.submit(
                _get_or_compute_analytics,
                sym,
                _resolve_price(tickers[sym]),
                None,
                force,
            )
            for sym in SUPPORTED_SYMBOLS
        }

        try:
            news_payload = news_future.result() or {}
            sentiment_summary = news_payload.get("sentiment_summary") or {}
        except Exception as exc:
            logger.warning("Failed to fetch news sentiment for overview: %s", exc)
            sentiment_summary = {}

        assets: dict[str, Any] = {}
        for sym in SUPPORTED_SYMBOLS:
            sr, forecast = analytics_futures[sym].result()
            supports = sr.get("supports") or []
            resistances = sr.get("resistances") or []
            assets[sym] = {
                "ticker": tickers[sym],
                "nearest_support": supports[0] if supports else None,
                "nearest_resistance": resistances[0] if resistances else None,
                "forecast_summary": {
                    "predicted_close": forecast["predicted_close"],
                    "predicted_return_pct": forecast["predicted_return_pct"],
                    "range_low_p10": forecast["range_low_p10"],
                    "range_high_p90": forecast["range_high_p90"],
                    "direction": forecast["direction"],
                    "confidence_score": forecast["confidence_score"],
                    "regime": forecast["regime"],
                },
                "news_sentiment": _sanitize_for_json(
                    sentiment_summary.get(sym) or dict(DEFAULT_NEWS_SENTIMENT)
                ),
            }

    return {
        "assets": assets,
        "updated_at": _utc_now_iso(),
    }


@app.get("/api/asset/{symbol}")
def get_asset_dashboard(
    symbol: str,
    timeframe: str = Query(default="1d"),
    force: bool = Query(default=False),
) -> dict[str, Any]:
    """Return full chart candles, EMAs, S/R levels, and 1D ML forecast for an asset."""
    sym = symbol.strip().upper()
    tf = timeframe.strip().lower()

    if sym not in SUPPORTED_SYMBOLS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported symbol '{symbol}'. "
                f"Supported symbols: {', '.join(SUPPORTED_SYMBOLS)}"
            ),
        )
    if tf not in SUPPORTED_TIMEFRAMES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported timeframe '{timeframe}'. "
                f"Supported timeframes: {', '.join(SUPPORTED_TIMEFRAMES)}"
            ),
        )

    if tf == "1d":
        with ThreadPoolExecutor(max_workers=2) as pool:
            ticker_future = pool.submit(market_data.get_ticker, sym, force)
            ohlcv_future = pool.submit(market_data.get_ohlcv, sym, "1d", 500, force)
            ticker = _sanitize_for_json(ticker_future.result())
            raw_daily, data_source, is_fallback = ohlcv_future.result()

        daily_candles = _normalize_candles(raw_daily)
        current_price = _resolve_price(ticker, daily_candles)
        sr, forecast = _get_or_compute_analytics(
            sym,
            current_price=current_price,
            daily_candles=daily_candles,
            force_refresh=force,
        )

        candles = daily_candles[-365:]
        min_time = candles[0]["time"] if candles else None
        raw_emas = support_resistance.compute_ema_series(daily_candles)
        ema_series = _trim_ema_series(raw_emas, min_time)
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:
            ticker_future = pool.submit(market_data.get_ticker, sym, force)
            chart_future = pool.submit(market_data.get_ohlcv, sym, tf, 240, force)
            ticker = _sanitize_for_json(ticker_future.result())
            current_price = _resolve_price(ticker)
            analytics_future = pool.submit(
                _get_or_compute_analytics, sym, current_price, None, force
            )

            raw_chart, data_source, is_fallback = chart_future.result()
            sr, forecast = analytics_future.result()

        candles = _normalize_candles(raw_chart)
        min_time = candles[0]["time"] if candles else None
        raw_emas = support_resistance.compute_ema_series(candles)
        ema_series = _trim_ema_series(raw_emas, min_time)

    return {
        "symbol": sym,
        "timeframe": tf,
        "ticker": ticker,
        "candles": candles,
        "ema_series": ema_series,
        "support_resistance": sr,
        "forecast": forecast,
        "data_source": data_source,
        "is_fallback": bool(is_fallback),
        "updated_at": _utc_now_iso(),
    }


@app.get("/api/news")
def get_news_feed(
    asset: str = Query(default="ALL"),
    sentiment: str = Query(default="ALL"),
    force: bool = Query(default=False),
) -> dict[str, Any]:
    """Return financial news items and sentiment summary filtered by asset and sentiment."""
    norm_asset = (asset or "ALL").strip().upper() or "ALL"
    if norm_asset not in VALID_NEWS_ASSETS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported news asset filter '{asset}'. "
                f"Supported values: {', '.join(VALID_NEWS_ASSETS)}"
            ),
        )

    raw_sentiment = (sentiment or "ALL").strip().lower() or "all"
    norm_sentiment = VALID_NEWS_SENTIMENTS.get(raw_sentiment)
    if norm_sentiment is None:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported news sentiment filter '{sentiment}'. "
                "Supported values: ALL, Bullish, Bearish, Neutral"
            ),
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        news_fut = pool.submit(
            news_service.get_news, norm_asset, norm_sentiment, force
        )
        pressure_futs = {
            sym: pool.submit(market_data.get_buy_sell_pressure, sym, force)
            for sym in SUPPORTED_SYMBOLS
        }
        result = news_fut.result()
        market_pressure: dict[str, Any] = {}
        for sym, fut in pressure_futs.items():
            try:
                market_pressure[sym] = fut.result()
            except Exception as exc:
                logger.warning("Failed to compute buy/sell pressure for %s: %s", sym, exc)

    result["market_pressure"] = market_pressure
    return _sanitize_for_json(result)


@app.get("/api/pressure")
def get_market_pressure(force: bool = Query(default=False)) -> dict[str, Any]:
    """Return real-time Buy/Sell Pressure meters for BTC and XAUUSD."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {
            sym: pool.submit(market_data.get_buy_sell_pressure, sym, force)
            for sym in SUPPORTED_SYMBOLS
        }
        assets = {sym: futs[sym].result() for sym in SUPPORTED_SYMBOLS}
    return _sanitize_for_json({"assets": assets, "updated_at": _utc_now_iso()})


@app.get("/api/calendar")
def get_economic_calendar(
    impact: str = Query(default="ALL"),
    country: str = Query(default="ALL"),
    force: bool = Query(default=False),
) -> dict[str, Any]:
    """Return ForexFactory High/Medium impact economic calendar events localized in Thai."""
    norm_impact = (impact or "ALL").strip().upper() or "ALL"
    if norm_impact not in VALID_CALENDAR_IMPACTS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported calendar impact filter '{impact}'. "
                f"Supported values: {', '.join(VALID_CALENDAR_IMPACTS)}"
            ),
        )
    norm_country = (country or "ALL").strip().upper() or "ALL"
    result = news_service.get_forexfactory_calendar(
        impact=norm_impact,
        country=norm_country,
        force_refresh=force,
    )
    return _sanitize_for_json(result)
