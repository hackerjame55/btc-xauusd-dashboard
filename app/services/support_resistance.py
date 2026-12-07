"""Multi-method Support & Resistance and EMA technical indicator engine.

Pure NumPy + SciPy implementation (no runtime pandas dependency required).
Accepts any OHLCV structure: list[dict], dict[str, Sequence], or pandas DataFrame.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
from scipy.signal import find_peaks


def _extract_ohlcv(data: Any) -> dict[str, np.ndarray]:
    """Normalize OHLCV input (list[dict], dict of arrays, or DataFrame) to clean numpy arrays."""
    if data is None:
        return {
            "time": np.array([], dtype=np.int64),
            "open": np.array([], dtype=np.float64),
            "high": np.array([], dtype=np.float64),
            "low": np.array([], dtype=np.float64),
            "close": np.array([], dtype=np.float64),
            "volume": np.array([], dtype=np.float64),
        }

    if isinstance(data, (list, tuple)):
        if len(data) == 0:
            return _extract_ohlcv(None)
        times = np.array([int(r["time"]) for r in data], dtype=np.int64)
        opens = np.array([float(r["open"]) for r in data], dtype=np.float64)
        highs = np.array([float(r["high"]) for r in data], dtype=np.float64)
        lows = np.array([float(r["low"]) for r in data], dtype=np.float64)
        closes = np.array([float(r["close"]) for r in data], dtype=np.float64)
        volumes = np.array([float(r.get("volume", 0.0) or 0.0) for r in data], dtype=np.float64)
    else:
        times = np.asarray(data["time"], dtype=np.int64)
        opens = np.asarray(data["open"], dtype=np.float64)
        highs = np.asarray(data["high"], dtype=np.float64)
        lows = np.asarray(data["low"], dtype=np.float64)
        closes = np.asarray(data["close"], dtype=np.float64)
        try:
            volumes = np.asarray(data["volume"], dtype=np.float64)
        except (KeyError, IndexError, TypeError):
            volumes = np.zeros_like(closes, dtype=np.float64)

    n = min(len(times), len(opens), len(highs), len(lows), len(closes), len(volumes))
    if n == 0:
        return _extract_ohlcv(None)

    times = times[:n]
    opens = opens[:n]
    highs = highs[:n]
    lows = lows[:n]
    closes = closes[:n]
    volumes = np.where(np.isfinite(volumes[:n]) & (volumes[:n] >= 0.0), volumes[:n], 0.0)

    valid = (
        np.isfinite(opens)
        & np.isfinite(highs)
        & np.isfinite(lows)
        & np.isfinite(closes)
        & (closes > 0.0)
        & (highs > 0.0)
        & (lows > 0.0)
    )
    times = times[valid]
    opens = opens[valid]
    highs = highs[valid]
    lows = lows[valid]
    closes = closes[valid]
    volumes = volumes[valid]

    if len(times) == 0:
        return _extract_ohlcv(None)

    # Sort ascending by timestamp and deduplicate (keep last)
    order = np.argsort(times, kind="mergesort")
    times = times[order]
    opens = opens[order]
    highs = highs[order]
    lows = lows[order]
    closes = closes[order]
    volumes = volumes[order]

    # Deduplicate timestamps keeping the latest occurrence
    if len(times) > 1 and np.any(np.diff(times) == 0):
        keep = np.ones(len(times), dtype=bool)
        keep[:-1] = times[:-1] != times[1:]
        times = times[keep]
        opens = opens[keep]
        highs = highs[keep]
        lows = lows[keep]
        closes = closes[keep]
        volumes = volumes[keep]

    return {
        "time": times,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
    }


def _ema_array(values: np.ndarray, period: int, min_periods: int | None = None) -> np.ndarray:
    """Compute EMA with SMA seed at min_periods; earlier entries are NaN."""
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out

    req = period if min_periods is None else min_periods
    if n < req:
        return out

    alpha = 2.0 / (period + 1.0)
    start_idx = req - 1
    out[start_idx] = float(np.mean(values[:req]))
    for i in range(start_idx + 1, n):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def _atr_array(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Compute Wilder's Average True Range (ATR)."""
    n = len(close)
    if n == 0:
        return np.array([], dtype=np.float64)

    tr = np.empty(n, dtype=np.float64)
    tr[0] = max(high[0] - low[0], 0.0)
    if n > 1:
        prev_close = close[:-1]
        hl = high[1:] - low[1:]
        hc = np.abs(high[1:] - prev_close)
        lc = np.abs(low[1:] - prev_close)
        tr[1:] = np.maximum(hl, np.maximum(hc, lc))

    atr = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        # Running average fallback for short series
        atr = np.cumsum(tr) / np.arange(1, n + 1, dtype=np.float64)
        return atr

    atr[period - 1] = float(np.mean(tr[:period]))
    alpha = 1.0 / period
    for i in range(period, n):
        atr[i] = (1.0 - alpha) * atr[i - 1] + alpha * tr[i]
    # Fill leading values gracefully for internal uses if needed
    atr[: period - 1] = np.cumsum(tr[: period - 1]) / np.arange(1, period, dtype=np.float64)
    return atr


def compute_ema_series(df: Any) -> dict[str, list[dict]]:
    """Compute EMA 20, EMA 50, EMA 200 time series for chart overlay.

    Returns:
        {"ema20": [{"time": int, "value": float}, ...], "ema50": [...], "ema200": [...]}
    """
    ohlcv = _extract_ohlcv(df)
    times = ohlcv["time"]
    closes = ohlcv["close"]

    result: dict[str, list[dict]] = {"ema20": [], "ema50": [], "ema200": []}
    if len(closes) == 0:
        return result

    for key, period in (("ema20", 20), ("ema50", 50), ("ema200", 200)):
        arr = _ema_array(closes, period=period, min_periods=period)
        series: list[dict] = []
        for t, val in zip(times, arr):
            if np.isfinite(val):
                series.append({"time": int(t), "value": round(float(val), 2)})
        result[key] = series

    return result


def _round_step_for_symbol(symbol: str, price: float) -> float:
    sym = (symbol or "").upper().strip()
    if sym == "BTC":
        return 1000.0
    if sym == "XAUUSD":
        return 50.0
    if price >= 10000:
        return 1000.0
    if price >= 1000:
        return 50.0
    if price >= 100:
        return 10.0
    return 1.0


def _compute_classic_pivots(high_val: float, low_val: float, close_val: float) -> dict[str, float]:
    pp = (high_val + low_val + close_val) / 3.0
    rng = max(high_val - low_val, 0.0)
    r1 = 2.0 * pp - low_val
    s1 = 2.0 * pp - high_val
    r2 = pp + rng
    s2 = pp - rng
    r3 = high_val + 2.0 * (pp - low_val)
    s3 = low_val - 2.0 * (high_val - pp)
    return {
        "pp": round(float(pp), 2),
        "r1": round(float(r1), 2),
        "r2": round(float(r2), 2),
        "r3": round(float(r3), 2),
        "s1": round(float(s1), 2),
        "s2": round(float(s2), 2),
        "s3": round(float(s3), 2),
    }


def _compute_weekly_pivots(
    times: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray
) -> dict[str, float] | None:
    """Compute pivot levels from the previous completed ISO week (or prior 7 daily bars)."""
    n = len(times)
    if n < 8:
        return None

    # Identify ISO (year, week) of the latest candle and gather the immediately preceding week
    last_dt = datetime.fromtimestamp(int(times[-1]), tz=timezone.utc)
    last_yw = last_dt.isocalendar()[:2]

    prev_week_indices: list[int] = []
    target_yw: tuple[int, int] | None = None
    for idx in range(n - 2, -1, -1):
        dt = datetime.fromtimestamp(int(times[idx]), tz=timezone.utc)
        yw = dt.isocalendar()[:2]
        if yw == last_yw:
            continue
        if target_yw is None:
            target_yw = yw
        if yw == target_yw:
            prev_week_indices.append(idx)
        else:
            break

    if len(prev_week_indices) >= 3:
        prev_week_indices.reverse()
        w_high = float(np.max(high[prev_week_indices]))
        w_low = float(np.min(low[prev_week_indices]))
        w_close = float(close[prev_week_indices[-1]])
        return _compute_classic_pivots(w_high, w_low, w_close)

    # Fallback: prior 7 candles excluding current bar
    sl = slice(max(0, n - 8), n - 1)
    w_high = float(np.max(high[sl]))
    w_low = float(np.min(low[sl]))
    w_close = float(close[n - 2])
    return _compute_classic_pivots(w_high, w_low, w_close)


def _count_historical_touches(
    price_level: float,
    high: np.ndarray,
    low: np.ndarray,
    tolerance: float,
) -> int:
    """Count distinct non-adjacent candle touches within tolerance of a price level."""
    if len(high) == 0 or tolerance <= 0:
        return 0
    touched = (low - tolerance <= price_level) & (high + tolerance >= price_level)
    if not np.any(touched):
        return 0
    # Count distinct touch episodes (allow gap of >=2 bars between touches)
    indices = np.flatnonzero(touched)
    count = 1
    last_i = int(indices[0])
    for idx in indices[1:]:
        if int(idx) - last_i >= 3:
            count += 1
            last_i = int(idx)
    return int(count)


def _extract_swing_candidates(
    high: np.ndarray,
    low: np.ndarray,
    volume: np.ndarray,
    atr14: float,
) -> list[dict[str, Any]]:
    """Detect swing highs and lows using scipy.signal.find_peaks and cluster within 0.6 * ATR(14)."""
    n = len(high)
    if n < 5:
        return []

    tol = max(0.6 * atr14, 1e-6)
    has_volume = bool(np.any(volume > 0.0))
    if has_volume:
        # 20-bar rolling average volume for relative volume scoring
        kernel = np.ones(min(20, n), dtype=np.float64) / min(20, n)
        vol_sma = np.convolve(volume, kernel, mode="same")
        vol_sma = np.where(vol_sma > 0.0, vol_sma, np.mean(volume[volume > 0.0]))
        rel_vol = np.clip(volume / vol_sma, 0.5, 3.0)
    else:
        rel_vol = np.ones(n, dtype=np.float64)

    raw_swings: list[tuple[float, int, float, str]] = []  # (price, idx, weight, kind)

    # Multi-scale peak detection: local swings + major structural swings
    configs = [
        (3, 0.30 * atr14, 1.0),
        (7, 0.70 * atr14, 1.4),
    ]
    seen_high: set[int] = set()
    seen_low: set[int] = set()

    for dist, prom, scale_w in configs:
        if n <= dist * 2:
            continue
        hi_peaks, _ = find_peaks(high, distance=dist, prominence=max(prom, 1e-9))
        lo_peaks, _ = find_peaks(-low, distance=dist, prominence=max(prom, 1e-9))

        for idx in hi_peaks:
            i = int(idx)
            if i not in seen_high:
                seen_high.add(i)
                raw_swings.append((float(high[i]), i, scale_w, "Swing High"))
        for idx in lo_peaks:
            i = int(idx)
            if i not in seen_low:
                seen_low.add(i)
                raw_swings.append((float(low[i]), i, scale_w, "Swing Low"))

    # Relaxed fallback if series is very smooth/trending
    if len(raw_swings) < 4 and n >= 5:
        hi_peaks, _ = find_peaks(high, distance=2)
        lo_peaks, _ = find_peaks(-low, distance=2)
        for idx in hi_peaks:
            i = int(idx)
            if i not in seen_high:
                seen_high.add(i)
                raw_swings.append((float(high[i]), i, 0.8, "Swing High"))
        for idx in lo_peaks:
            i = int(idx)
            if i not in seen_low:
                seen_low.add(i)
                raw_swings.append((float(low[i]), i, 0.8, "Swing Low"))

    if not raw_swings:
        return []

    # Sort swings by price and cluster within 0.6 * ATR(14)
    raw_swings.sort(key=lambda x: x[0])
    clusters: list[list[tuple[float, int, float, str]]] = []
    for item in raw_swings:
        if not clusters:
            clusters.append([item])
            continue
        cur_cluster = clusters[-1]
        cluster_mean = float(np.mean([p[0] for p in cur_cluster]))
        if abs(item[0] - cluster_mean) <= tol:
            cur_cluster.append(item)
        else:
            clusters.append([item])

    candidates: list[dict[str, Any]] = []
    for cluster in clusters:
        weights = []
        recency_sum = 0.0
        vol_sum = 0.0
        kinds: set[str] = set()
        for price_val, idx, scale_w, kind in cluster:
            age = max(0, (n - 1) - idx)
            recency = float(np.exp(-age / 90.0))
            rv = float(rel_vol[idx])
            w = scale_w * (0.45 + 0.55 * recency) * (0.75 + 0.25 * rv)
            weights.append(w)
            recency_sum += recency
            vol_sum += rv
            kinds.add(kind)

        prices = np.array([c[0] for c in cluster], dtype=np.float64)
        w_arr = np.array(weights, dtype=np.float64)
        level_price = float(np.sum(prices * w_arr) / np.sum(w_arr))
        swing_touches = len(cluster)
        hist_touches = _count_historical_touches(level_price, high, low, tolerance=0.30 * atr14)
        touches = max(swing_touches, hist_touches)

        avg_rel_vol = vol_sum / len(cluster)
        # Score contribution from swing cluster
        raw_score = (
            min(swing_touches, 6) * 10.5
            + min(hist_touches, 8) * 2.5
            + min(recency_sum, 3.5) * 9.0
            + (avg_rel_vol - 0.5) * 6.0
        )

        if "Swing High" in kinds and "Swing Low" in kinds:
            method_name = "Swing S/R Flip"
            raw_score += 8.0
        elif "Swing High" in kinds:
            method_name = "Swing High Cluster"
        else:
            method_name = "Swing Low Cluster"

        candidates.append(
            {
                "price": level_price,
                "raw_score": float(raw_score),
                "touches": int(touches),
                "methods": [method_name],
                "family": "swing",
            }
        )

    return candidates


def _merge_side_candidates(
    candidates: list[dict[str, Any]],
    merge_tol: float,
    high: np.ndarray,
    low: np.ndarray,
    atr14: float,
) -> list[dict[str, Any]]:
    """Merge nearby candidate levels on one side of current price into confluence zones."""
    if not candidates:
        return []

    sorted_cands = sorted(candidates, key=lambda c: c["price"])
    groups: list[list[dict[str, Any]]] = []

    for cand in sorted_cands:
        if not groups:
            groups.append([cand])
            continue
        grp = groups[-1]
        grp_w = sum(max(x["raw_score"], 1.0) for x in grp)
        grp_price = sum(x["price"] * max(x["raw_score"], 1.0) for x in grp) / grp_w
        if abs(cand["price"] - grp_price) <= merge_tol:
            grp.append(cand)
        else:
            groups.append([cand])

    merged: list[dict[str, Any]] = []
    for grp in groups:
        total_w = sum(max(x["raw_score"], 1.0) for x in grp)
        weighted_price = sum(x["price"] * max(x["raw_score"], 1.0) for x in grp) / total_w

        # Combine scores with diminishing returns + multi-method confluence bonus
        sorted_scores = sorted((x["raw_score"] for x in grp), reverse=True)
        combined = sorted_scores[0]
        for idx, sc in enumerate(sorted_scores[1:], start=1):
            combined += sc * (0.55 ** idx)

        families = {x["family"] for x in grp}
        if len(families) >= 2:
            combined += 12.0 * (len(families) - 1)

        methods: list[str] = []
        for x in grp:
            for m in x["methods"]:
                if m not in methods:
                    methods.append(m)

        max_touches = max(x["touches"] for x in grp)
        hist_touches = _count_historical_touches(weighted_price, high, low, tolerance=0.30 * atr14)
        touches = max(max_touches, hist_touches)

        merged.append(
            {
                "price": float(weighted_price),
                "raw_score": float(combined),
                "touches": int(touches),
                "methods": methods,
                "family_count": len(families),
            }
        )

    return merged


def _select_levels_for_side(
    merged: list[dict[str, Any]],
    current_price: float,
    atr14: float,
    side: str,
    max_levels: int = 4,
    min_levels: int = 2,
) -> list[dict[str, Any]]:
    """Select well-spaced, high-confluence levels for support or resistance side."""
    is_res = side == "resistance"
    min_spacing = max(0.55 * atr14, current_price * 0.0025)
    max_reasonable_dist = max(14.0 * atr14, current_price * 0.30)

    # Filter strictly on the correct side (even after 2-decimal rounding)
    cur_rounded = round(current_price, 2)
    valid = []
    for item in merged:
        p_round = round(item["price"], 2)
        if p_round <= 0.0:
            continue
        if is_res and p_round > cur_rounded:
            valid.append(item)
        elif (not is_res) and p_round < cur_rounded:
            valid.append(item)

    # Rank candidates balancing confluence strength with practical proximity
    def rank_key(item: dict[str, Any]) -> float:
        dist_atr = abs(item["price"] - current_price) / max(atr14, 1e-6)
        # Mild decay for very distant levels so nearby actionable zones win
        prox_factor = 1.0 / (1.0 + 0.06 * max(0.0, dist_atr - 1.5))
        return item["raw_score"] * prox_factor

    nearby = [x for x in valid if abs(x["price"] - current_price) <= max_reasonable_dist]
    pool = nearby if len(nearby) >= min_levels else valid
    pool_sorted = sorted(pool, key=rank_key, reverse=True)

    selected: list[dict[str, Any]] = []
    for cand in pool_sorted:
        if len(selected) >= max_levels:
            break
        if all(abs(cand["price"] - s["price"]) >= min_spacing for s in selected):
            selected.append(cand)

    # Relax spacing slightly if we still have fewer than min_levels from real candidates
    if len(selected) < min_levels:
        relaxed_spacing = max(0.25 * atr14, current_price * 0.001)
        for cand in pool_sorted:
            if len(selected) >= min_levels:
                break
            if cand in selected:
                continue
            if all(abs(cand["price"] - s["price"]) >= relaxed_spacing for s in selected):
                selected.append(cand)

    # Fallback ATR / extension levels for ATH/ATL/strong-trend edge cases
    ext_mult = 1.0
    while len(selected) < min_levels and ext_mult <= 12.0:
        step = ext_mult * max(atr14, current_price * 0.015)
        ext_price = current_price + step if is_res else current_price - step
        ext_rounded = round(ext_price, 2)
        valid_side = (ext_rounded > cur_rounded) if is_res else (0.0 < ext_rounded < cur_rounded)
        if valid_side and all(abs(ext_price - s["price"]) >= min_spacing * 0.6 for s in selected):
            selected.append(
                {
                    "price": float(ext_price),
                    "raw_score": 32.0,
                    "touches": 0,
                    "methods": ["ATR Extension"],
                    "family_count": 1,
                }
            )
        ext_mult += 1.0

    # Sort strictly: resistances ascending from current_price; supports descending from current_price
    selected.sort(key=lambda x: x["price"], reverse=(not is_res))
    selected = selected[:max_levels]

    # Normalize scores to [15.0, 99.0] and map to strength label
    prefix = "R" if is_res else "S"
    formatted: list[dict[str, Any]] = []
    for idx, item in enumerate(selected, start=1):
        # Smooth logistic-like scaling where raw_score ~ 80 maps near 85-95
        norm_score = float(np.clip(100.0 * (1.0 - np.exp(-item["raw_score"] / 52.0)), 18.0, 98.5))
        norm_score = round(norm_score, 1)
        if norm_score >= 70.0:
            strength = "Strong"
        elif norm_score >= 45.0:
            strength = "Moderate"
        else:
            strength = "Watch"

        price_val = round(float(item["price"]), 2)
        dist_pct = round(((price_val - current_price) / current_price) * 100.0, 2)

        formatted.append(
            {
                "label": f"{prefix}{idx}",
                "price": price_val,
                "type": side,
                "strength": strength,
                "score": norm_score,
                "touches": int(item["touches"]),
                "distance_pct": dist_pct,
                "methods": list(item["methods"]),
            }
        )

    return formatted


def compute_support_resistance(
    df_daily: Any, current_price: float, symbol: str
) -> dict[str, Any]:
    """Compute multi-method confluence Support & Resistance levels, Daily Pivots, EMAs, and ATR(14)."""
    ohlcv = _extract_ohlcv(df_daily)
    times = ohlcv["time"]
    high = ohlcv["high"]
    low = ohlcv["low"]
    close = ohlcv["close"]
    volume = ohlcv["volume"]
    n = len(close)

    if n == 0:
        cur = float(current_price) if np.isfinite(current_price) and current_price > 0 else 100.0
        atr14 = round(cur * 0.02, 2)
        pivots = _compute_classic_pivots(cur * 1.01, cur * 0.99, cur)
        return {
            "resistances": _select_levels_for_side([], cur, atr14, "resistance"),
            "supports": _select_levels_for_side([], cur, atr14, "support"),
            "pivots": pivots,
            "emas": {"ema20": round(cur, 2), "ema50": round(cur, 2), "ema200": None},
            "atr14": atr14,
        }

    cur = float(current_price)
    if not np.isfinite(cur) or cur <= 0.0:
        cur = float(close[-1])

    # ATR(14)
    atr_arr = _atr_array(high, low, close, period=14)
    atr14 = float(atr_arr[-1]) if len(atr_arr) > 0 and np.isfinite(atr_arr[-1]) else 0.0
    if atr14 <= 0.0:
        atr14 = max(cur * 0.015, 0.01)

    # EMAs
    ema20_arr = _ema_array(close, period=20, min_periods=min(20, n))
    ema50_arr = _ema_array(close, period=50, min_periods=min(50, n))
    ema200_arr = _ema_array(close, period=200, min_periods=200)

    ema20_val = round(float(ema20_arr[-1]), 2) if np.isfinite(ema20_arr[-1]) else round(cur, 2)
    ema50_val = round(float(ema50_arr[-1]), 2) if np.isfinite(ema50_arr[-1]) else round(cur, 2)
    ema200_val = (
        round(float(ema200_arr[-1]), 2)
        if len(ema200_arr) > 0 and np.isfinite(ema200_arr[-1])
        else None
    )

    # Daily Classic Pivots (previous completed daily candle)
    prev_idx = -2 if n >= 2 else -1
    prev_h = float(high[prev_idx])
    prev_l = float(low[prev_idx])
    prev_c = float(close[prev_idx])
    pivots = _compute_classic_pivots(prev_h, prev_l, prev_c)

    # Gather all candidate levels across 4 independent methods
    candidates: list[dict[str, Any]] = []

    # 1. Swing High / Low Clusters
    candidates.extend(_extract_swing_candidates(high, low, volume, atr14))

    # 2. Classic Daily Pivots + Fibonacci Pivots + Weekly Pivots
    for key, base_score in (
        ("pp", 24.0),
        ("r1", 26.0),
        ("s1", 26.0),
        ("r2", 22.0),
        ("s2", 22.0),
        ("r3", 18.0),
        ("s3", 18.0),
    ):
        pval = pivots[key]
        if pval > 0.0:
            candidates.append(
                {
                    "price": pval,
                    "raw_score": base_score,
                    "touches": 0,
                    "methods": ["Daily Pivot"],
                    "family": "pivot",
                }
            )

    prev_rng = max(prev_h - prev_l, 0.0)
    pp = pivots["pp"]
    if prev_rng > 0.0:
        for mult, sc in ((0.382, 18.0), (0.618, 22.0), (1.0, 19.0)):
            for sign in (1.0, -1.0):
                fp = pp + sign * mult * prev_rng
                if fp > 0.0:
                    candidates.append(
                        {
                            "price": float(fp),
                            "raw_score": sc,
                            "touches": 0,
                            "methods": ["Fibonacci Pivot"],
                            "family": "fib_pivot",
                        }
                    )

    weekly_pivots = _compute_weekly_pivots(times, high, low, close)
    if weekly_pivots is not None:
        for key, sc in (("pp", 30.0), ("r1", 32.0), ("s1", 32.0), ("r2", 25.0), ("s2", 25.0)):
            wp = weekly_pivots[key]
            if wp > 0.0:
                candidates.append(
                    {
                        "price": wp,
                        "raw_score": sc,
                        "touches": 0,
                        "methods": ["Weekly Pivot"],
                        "family": "weekly_pivot",
                    }
                )

    # 3. Dynamic EMA levels
    for ema_name, ema_val, sc in (
        ("EMA 20", ema20_val, 26.0),
        ("EMA 50", ema50_val, 32.0),
        ("EMA 200", ema200_val, 40.0),
    ):
        if ema_val is not None and ema_val > 0.0:
            candidates.append(
                {
                    "price": float(ema_val),
                    "raw_score": sc,
                    "touches": 0,
                    "methods": [ema_name],
                    "family": "ema",
                }
            )

    # 4. Psychological Round Numbers
    round_step = _round_step_for_symbol(symbol, cur)
    base_round = np.floor(cur / round_step) * round_step
    for k in range(-8, 9):
        lvl = float(base_round + k * round_step)
        if lvl <= 0.0:
            continue
        if abs(lvl - cur) > max(12.0 * atr14, cur * 0.25):
            continue
        major_mult = 5.0 if round_step >= 50.0 else 10.0
        is_major = abs(lvl % (round_step * major_mult)) < 1e-6
        candidates.append(
            {
                "price": lvl,
                "raw_score": 28.0 if is_major else 19.0,
                "touches": 0,
                "methods": ["Psychological Level"],
                "family": "psychological",
            }
        )

    # Split candidates strictly above / below current_price BEFORE merging so confluence never crosses spot
    cur_rounded = round(cur, 2)
    res_candidates = [c for c in candidates if round(c["price"], 2) > cur_rounded]
    sup_candidates = [c for c in candidates if 0.0 < round(c["price"], 2) < cur_rounded]

    merge_tol = max(0.6 * atr14, cur * 0.002)
    merged_res = _merge_side_candidates(res_candidates, merge_tol, high, low, atr14)
    merged_sup = _merge_side_candidates(sup_candidates, merge_tol, high, low, atr14)

    resistances = _select_levels_for_side(
        merged_res, cur, atr14, side="resistance", max_levels=4, min_levels=2
    )
    supports = _select_levels_for_side(
        merged_sup, cur, atr14, side="support", max_levels=4, min_levels=2
    )

    return {
        "resistances": resistances,
        "supports": supports,
        "pivots": pivots,
        "emas": {
            "ema20": ema20_val,
            "ema50": ema50_val,
            "ema200": ema200_val,
        },
        "atr14": round(float(atr14), 2),
    }
