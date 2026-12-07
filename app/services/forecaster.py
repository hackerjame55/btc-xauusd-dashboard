"""1-Day Quantitative ML Forecasting Engine (LightGBM Quantile + Ridge + HMM Regime).

Pure NumPy + SciPy + scikit-learn + LightGBM + hmmlearn implementation
(no runtime pandas dependency). Strictly causal / zero-lookahead feature
engineering and expanding-window walk-forward backtest.
"""

from __future__ import annotations

import warnings
from datetime import datetime, timezone
from typing import Any

import numpy as np
from hmmlearn.hmm import GaussianHMM
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DISCLAIMER_TH = (
    "การพยากรณ์นี้คำนวณจากโมเดลสถิติและ Machine Learning "
    "(LightGBM + Ridge + HMM) เพื่อประกอบการวิเคราะห์เท่านั้น ไม่ใช่คำแนะนำในการลงทุน"
)

FEATURE_SPEC: list[tuple[str, str]] = [
    ("ret_1d", "ผลตอบแทนย้อนหลัง 1 วัน (1D Return)"),
    ("ret_2d", "ผลตอบแทนย้อนหลัง 2 วัน (2D Return)"),
    ("ret_3d", "ผลตอบแทนย้อนหลัง 3 วัน (3D Return)"),
    ("ret_5d", "ผลตอบแทนย้อนหลัง 5 วัน (5D Return)"),
    ("ret_10d", "ผลตอบแทนย้อนหลัง 10 วัน (10D Return)"),
    ("ret_20d", "ผลตอบแทนย้อนหลัง 20 วัน (20D Return)"),
    ("rsi_14", "ดัชนีแรงซื้อขาย RSI(14)"),
    ("macd", "เส้นโมเมนตัม MACD"),
    ("macd_signal", "เส้นสัญญาณ MACD Signal"),
    ("macd_hist", "ฮิสโตแกรม MACD Histogram"),
    ("roc_10", "อัตราการเปลี่ยนแปลง ROC(10)"),
    ("atr_14_pct", "ความผันผวน ATR(14) / ราคา"),
    ("bb_pct_b", "ตำแหน่งราคา Bollinger %B(20)"),
    ("bb_width", "ความกว้างกรอบ Bollinger Width(20)"),
    ("hl_range_ratio", "สัดส่วนกรอบราคา High-Low รายวัน"),
    ("vol_std_10", "ความผันผวนผลตอบแทน 10 วัน (Std 10D)"),
    ("vol_std_20", "ความผันผวนผลตอบแทน 20 วัน (Std 20D)"),
    ("dist_ema_20", "ระยะห่างราคาจาก EMA 20"),
    ("dist_ema_50", "ระยะห่างราคาจาก EMA 50"),
    ("dist_ema_200", "ระยะห่างราคาจาก EMA 200"),
    ("vol_ratio_20", "สัดส่วนวอลุ่ม Volume / SMA(20)"),
    ("dow_sin", "รอบวันในสัปดาห์ (Day-of-Week Sin)"),
    ("dow_cos", "รอบวันในสัปดาห์ (Day-of-Week Cos)"),
]

FEATURE_NAMES: list[str] = [f[0] for f in FEATURE_SPEC]
FEATURE_LABELS_TH: dict[str, str] = dict(FEATURE_SPEC)

REGIME_LABELS_TH: dict[str, str] = {
    "Bullish Trend": "แนวโน้มขาขึ้น",
    "Bearish Trend": "แนวโน้มขาลง",
    "Sideways / High-Vol": "ไซด์เวย์ / ผันผวนสูง",
}


def _extract_ohlcv(data: Any) -> dict[str, np.ndarray]:
    """Normalize OHLCV input (list[dict], dict of arrays, or DataFrame) to clean numpy arrays."""
    if data is None:
        empty_f = np.array([], dtype=np.float64)
        return {
            "time": np.array([], dtype=np.int64),
            "open": empty_f,
            "high": empty_f,
            "low": empty_f,
            "close": empty_f,
            "volume": empty_f,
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

    order = np.argsort(times, kind="mergesort")
    times = times[order]
    opens = opens[order]
    highs = highs[order]
    lows = lows[order]
    closes = closes[order]
    volumes = volumes[order]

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


def _causal_ema(values: np.ndarray, span: int) -> np.ndarray:
    """Strictly causal EMA starting from values[0] (equivalent to pandas ewm(span, adjust=False))."""
    n = len(values)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    alpha = 2.0 / (span + 1.0)
    out[0] = values[0]
    for i in range(1, n):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def _causal_rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal rolling mean using only indices <= t."""
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < window or window <= 0:
        return out
    cs = np.cumsum(np.insert(values, 0, 0.0))
    out[window - 1 :] = (cs[window:] - cs[:-window]) / float(window)
    return out


def _causal_rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal rolling standard deviation (ddof=1) using only indices <= t."""
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < window or window < 2:
        return out
    for i in range(window - 1, n):
        seg = values[i - window + 1 : i + 1]
        if np.all(np.isfinite(seg)):
            out[i] = float(np.std(seg, ddof=1))
    return out


def _causal_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    """Strictly causal Wilder's RSI(14)."""
    n = len(close)
    rsi = np.full(n, 50.0, dtype=np.float64)
    if n <= period:
        return rsi

    deltas = np.diff(close)
    gains = np.where(deltas > 0.0, deltas, 0.0)
    losses = np.where(deltas < 0.0, -deltas, 0.0)

    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))

    def _calc(ag: float, al: float) -> float:
        if al <= 1e-12 and ag <= 1e-12:
            return 50.0
        if al <= 1e-12:
            return 100.0
        rs = ag / al
        return 100.0 - (100.0 / (1.0 + rs))

    rsi[period] = _calc(avg_gain, avg_loss)
    for i in range(period + 1, n):
        g = gains[i - 1]
        l = losses[i - 1]
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period
        rsi[i] = _calc(avg_gain, avg_loss)
    return rsi


def _causal_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Strictly causal Wilder's ATR(14)."""
    n = len(close)
    if n == 0:
        return np.array([], dtype=np.float64)
    tr = np.empty(n, dtype=np.float64)
    tr[0] = max(high[0] - low[0], 0.0)
    if n > 1:
        prev_c = close[:-1]
        tr[1:] = np.maximum(
            high[1:] - low[1:],
            np.maximum(np.abs(high[1:] - prev_c), np.abs(low[1:] - prev_c)),
        )
    atr = np.empty(n, dtype=np.float64)
    if n < period:
        return np.cumsum(tr) / np.arange(1, n + 1, dtype=np.float64)
    atr[: period - 1] = np.cumsum(tr[: period - 1]) / np.arange(1, period, dtype=np.float64)
    atr[period - 1] = float(np.mean(tr[:period]))
    alpha = 1.0 / period
    for i in range(period, n):
        atr[i] = (1.0 - alpha) * atr[i - 1] + alpha * tr[i]
    return atr


def _build_features(ohlcv: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal feature matrix X (N x 23), 1D returns, vol_10, and atr_pct."""
    times = ohlcv["time"]
    high = ohlcv["high"]
    low = ohlcv["low"]
    close = ohlcv["close"]
    volume = ohlcv["volume"]
    n = len(close)

    log_close = np.log(close)

    def _lag_log_ret(lag: int) -> np.ndarray:
        arr = np.full(n, np.nan, dtype=np.float64)
        if n > lag:
            arr[lag:] = log_close[lag:] - log_close[:-lag]
        return arr

    ret_1d = _lag_log_ret(1)
    ret_2d = _lag_log_ret(2)
    ret_3d = _lag_log_ret(3)
    ret_5d = _lag_log_ret(5)
    ret_10d = _lag_log_ret(10)
    ret_20d = _lag_log_ret(20)

    # Momentum / Oscillators
    rsi_14 = _causal_rsi(close, period=14)
    ema12 = _causal_ema(close, span=12)
    ema26 = _causal_ema(close, span=26)
    macd = (ema12 - ema26) / np.maximum(close, 1e-12)
    macd_signal = _causal_ema(macd, span=9)
    macd_hist = macd - macd_signal

    roc_10 = np.full(n, np.nan, dtype=np.float64)
    if n > 10:
        roc_10[10:] = (close[10:] / close[:-10]) - 1.0

    # Volatility & Range
    atr_14 = _causal_atr(high, low, close, period=14)
    atr_14_pct = atr_14 / np.maximum(close, 1e-12)

    sma_20 = _causal_rolling_mean(close, window=20)
    std_20_px = _causal_rolling_std(close, window=20)
    bb_upper = sma_20 + 2.0 * std_20_px
    bb_lower = sma_20 - 2.0 * std_20_px
    bb_span = bb_upper - bb_lower
    bb_pct_b = np.where(
        np.isfinite(bb_span) & (bb_span > 1e-12),
        (close - bb_lower) / np.where(bb_span > 1e-12, bb_span, 1.0),
        0.5,
    )
    bb_width = np.where(
        np.isfinite(sma_20) & (sma_20 > 1e-12) & np.isfinite(bb_span),
        bb_span / np.where(sma_20 > 1e-12, sma_20, 1.0),
        0.0,
    )

    hl_range_ratio = np.maximum(high - low, 0.0) / np.maximum(close, 1e-12)
    vol_std_10 = _causal_rolling_std(ret_1d, window=10)
    vol_std_20 = _causal_rolling_std(ret_1d, window=20)

    # Distance to EMA 20 / 50 / 200 (strictly causal)
    ema20 = _causal_ema(close, span=20)
    ema50 = _causal_ema(close, span=50)
    ema200 = _causal_ema(close, span=200)
    dist_ema_20 = (close - ema20) / np.maximum(ema20, 1e-12)
    dist_ema_50 = (close - ema50) / np.maximum(ema50, 1e-12)
    dist_ema_200 = (close - ema200) / np.maximum(ema200, 1e-12)

    # Volume / SMA(Volume, 20) — safely handle zero-volume assets (e.g. XAUUSD spot)
    vol_sma_20 = _causal_rolling_mean(volume, window=20)
    vol_ratio_20 = np.where(
        np.isfinite(vol_sma_20) & (vol_sma_20 > 1e-12),
        volume / np.where(vol_sma_20 > 1e-12, vol_sma_20, 1.0),
        1.0,
    )
    vol_ratio_20 = np.clip(vol_ratio_20, 0.0, 10.0)

    # Cyclical Day-of-Week
    weekdays = np.array(
        [datetime.fromtimestamp(int(t), tz=timezone.utc).weekday() for t in times],
        dtype=np.float64,
    )
    dow_sin = np.sin(2.0 * np.pi * weekdays / 7.0)
    dow_cos = np.cos(2.0 * np.pi * weekdays / 7.0)

    X = np.column_stack(
        [
            ret_1d,
            ret_2d,
            ret_3d,
            ret_5d,
            ret_10d,
            ret_20d,
            rsi_14,
            macd,
            macd_signal,
            macd_hist,
            roc_10,
            atr_14_pct,
            bb_pct_b,
            bb_width,
            hl_range_ratio,
            vol_std_10,
            vol_std_20,
            dist_ema_20,
            dist_ema_50,
            dist_ema_200,
            vol_ratio_20,
            dow_sin,
            dow_cos,
        ]
    )
    return X, ret_1d, vol_std_10, atr_14_pct


def _detect_market_regime(ret_1d: np.ndarray, vol_10: np.ndarray) -> dict[str, Any]:
    """Detect market regime using 3-state GaussianHMM on standardized [ret_1d, vol_10]."""
    valid_mask = np.isfinite(ret_1d) & np.isfinite(vol_10)
    r_valid = ret_1d[valid_mask]
    v_valid = vol_10[valid_mask]

    latest_vol = float(v_valid[-1]) if len(v_valid) > 0 and np.isfinite(v_valid[-1]) else 0.01
    vol_pct = round(max(latest_vol * 100.0, 0.01), 2)

    # Fallback heuristic if insufficient data or constant series
    def _fallback_regime() -> dict[str, Any]:
        recent_r = float(np.mean(r_valid[-10:])) if len(r_valid) >= 5 else 0.0
        med_v = float(np.median(v_valid)) if len(v_valid) >= 5 else latest_vol
        if latest_vol > 1.5 * max(med_v, 1e-6) and abs(recent_r) < 0.002:
            state = "Sideways / High-Vol"
        elif recent_r > 0.0012:
            state = "Bullish Trend"
        elif recent_r < -0.0012:
            state = "Bearish Trend"
        else:
            state = "Sideways / High-Vol"
        return {
            "state": state,
            "label_th": REGIME_LABELS_TH[state],
            "volatility_pct": vol_pct,
        }

    if len(r_valid) < 40 or float(np.std(r_valid)) < 1e-8 or float(np.std(v_valid)) < 1e-8:
        return _fallback_regime()

    obs = np.column_stack([r_valid, v_valid])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scaler = StandardScaler()
            obs_scaled = scaler.fit_transform(obs)
            hmm = GaussianHMM(
                n_components=3,
                covariance_type="full",
                random_state=42,
                n_iter=100,
            )
            hmm.fit(obs_scaled)
            hidden_states = hmm.predict(obs_scaled)
            current_state_id = int(hidden_states[-1])

        # Compute mean return & volatility per HMM state in original scale
        state_stats: list[tuple[int, float, float]] = []
        for s_id in range(3):
            mask = hidden_states == s_id
            if np.any(mask):
                mu_r = float(np.mean(r_valid[mask]))
                mu_v = float(np.mean(v_valid[mask]))
            else:
                # Inverse-transform HMM mean if state had zero decoded points
                unscaled = scaler.inverse_transform(hmm.means_[s_id : s_id + 1])[0]
                mu_r = float(unscaled[0])
                mu_v = float(unscaled[1])
            state_stats.append((s_id, mu_r, mu_v))

        # Map the 3 states cleanly into Bullish Trend, Bearish Trend, Sideways / High-Vol
        # First check if one state is distinctly extreme volatility with weak trend
        vols = [st[2] for st in state_stats]
        med_state_vol = float(np.median(vols))
        high_vol_idx = int(np.argmax(vols))
        hv_id, hv_r, hv_v = state_stats[high_vol_idx]

        state_map: dict[int, str] = {}
        if hv_v > 1.45 * max(med_state_vol, 1e-6) and abs(hv_r) < 0.5 * hv_v:
            state_map[hv_id] = "Sideways / High-Vol"
            remaining = [st for st in state_stats if st[0] != hv_id]
            remaining.sort(key=lambda x: x[1])
            state_map[remaining[0][0]] = "Bearish Trend"
            state_map[remaining[1][0]] = "Bullish Trend"
        else:
            by_ret = sorted(state_stats, key=lambda x: x[1])
            state_map[by_ret[0][0]] = "Bearish Trend"
            state_map[by_ret[1][0]] = "Sideways / High-Vol"
            state_map[by_ret[2][0]] = "Bullish Trend"

        state_name = state_map.get(current_state_id, "Sideways / High-Vol")
        return {
            "state": state_name,
            "label_th": REGIME_LABELS_TH[state_name],
            "volatility_pct": vol_pct,
        }
    except Exception:
        return _fallback_regime()


def _fit_ensemble_models(
    X_train: np.ndarray, y_train: np.ndarray
) -> tuple[LGBMRegressor, LGBMRegressor, LGBMRegressor, Pipeline]:
    """Fit LightGBM quantile models (P10, P50, P90) and StandardScaler + Ridge(alpha=10.0)."""
    n_samples = len(X_train)
    min_child = min(15, max(5, n_samples // 8))

    def _make_lgbm(alpha: float) -> LGBMRegressor:
        return LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=120,
            learning_rate=0.05,
            max_depth=4,
            num_leaves=15,
            min_child_samples=min_child,
            random_state=42,
            verbosity=-1,
            n_jobs=1,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_p10 = _make_lgbm(0.10)
        m_p50 = _make_lgbm(0.50)
        m_p90 = _make_lgbm(0.90)
        ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))])

        m_p10.fit(X_train, y_train)
        m_p50.fit(X_train, y_train)
        m_p90.fit(X_train, y_train)
        ridge.fit(X_train, y_train)

    return m_p10, m_p50, m_p90, ridge


def _blend_and_bound_returns(
    p10: float,
    p50: float,
    p90: float,
    ridge_pred: float,
    atr_pct: float,
) -> tuple[float, float, float]:
    """Blend P50 + Ridge (70/30) and enforce monotonic P10 <= pred <= P90 with ATR floor."""
    clip_bound = 0.25
    p10_c = float(np.clip(p10, -clip_bound, clip_bound))
    p50_c = float(np.clip(p50, -clip_bound, clip_bound))
    p90_c = float(np.clip(p90, -clip_bound, clip_bound))
    ridge_c = float(np.clip(ridge_pred, -clip_bound, clip_bound))

    pred_ret = 0.70 * p50_c + 0.30 * ridge_c
    safe_atr = max(float(atr_pct) if np.isfinite(atr_pct) else 0.01, 0.0025)
    min_half = max(0.35 * safe_atr, 0.0025)

    low_ret = min(p10_c, pred_ret - min_half)
    high_ret = max(p90_c, pred_ret + min_half)

    low_ret = float(np.clip(low_ret, -0.35, pred_ret - 0.0005))
    high_ret = float(np.clip(high_ret, pred_ret + 0.0005, 0.35))
    return low_ret, pred_ret, high_ret


def _run_walk_forward_backtest(
    X_all: np.ndarray,
    y_all: np.ndarray,
    close: np.ndarray,
    times: np.ndarray,
    atr_pct_all: np.ndarray,
    valid_indices: np.ndarray,
    window_days: int = 60,
    refit_step: int = 10,
) -> dict[str, Any]:
    """Expanding-window walk-forward backtest with step-10 refit and strict zero lookahead."""
    total = len(valid_indices)
    min_train = min(50, max(20, total // 2))
    actual_window = min(window_days, max(0, total - min_train))

    if actual_window < 5:
        return {
            "window_days": 0,
            "directional_accuracy_pct": 50.0,
            "mae": 0.0,
            "mape_pct": 0.0,
            "band_coverage_pct": 80.0,
            "recent_predictions": [],
        }

    bt_start = total - actual_window
    records: list[dict[str, Any]] = []
    hits: list[float] = []
    abs_errs: list[float] = []
    apes: list[float] = []
    in_bands: list[float] = []

    pos = bt_start
    while pos < total:
        # Strict no-lookahead: train ONLY on samples strictly before pos
        # Sample pos-1 has target close[t_{pos-1}+1] == close[t_pos], known at bar pos
        X_tr = X_all[:pos]
        y_tr = y_all[:pos]
        m_p10, m_p50, m_p90, ridge = _fit_ensemble_models(X_tr, y_tr)

        batch_end = min(pos + refit_step, total)
        X_eval = X_all[pos:batch_end]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred_p10 = m_p10.predict(X_eval)
            pred_p50 = m_p50.predict(X_eval)
            pred_p90 = m_p90.predict(X_eval)
            pred_ridge = ridge.predict(X_eval)

        for offset in range(batch_end - pos):
            sample_k = pos + offset
            bar_t = int(valid_indices[sample_k])
            base_c = float(close[bar_t])
            actual_c = float(close[bar_t + 1])
            actual_r = float(y_all[sample_k])
            atr_p = float(atr_pct_all[bar_t])

            low_r, pred_r, high_r = _blend_and_bound_returns(
                float(pred_p10[offset]),
                float(pred_p50[offset]),
                float(pred_p90[offset]),
                float(pred_ridge[offset]),
                atr_p,
            )

            pred_px = round(base_c * float(np.exp(pred_r)), 2)
            low_px = round(base_c * float(np.exp(low_r)), 2)
            high_px = round(base_c * float(np.exp(high_r)), 2)
            if low_px > pred_px:
                low_px = round(pred_px - 0.01, 2)
            if high_px < pred_px:
                high_px = round(pred_px + 0.01, 2)

            hit_dir = bool((pred_r >= 0.0 and actual_r >= 0.0) or (pred_r < 0.0 and actual_r < 0.0))
            in_band = bool(low_px <= actual_c <= high_px)
            err = abs(actual_c - pred_px)
            ape = err / max(actual_c, 1e-12)

            hits.append(1.0 if hit_dir else 0.0)
            in_bands.append(1.0 if in_band else 0.0)
            abs_errs.append(err)
            apes.append(ape)

            dt_str = datetime.fromtimestamp(int(times[bar_t + 1]), tz=timezone.utc).strftime(
                "%Y-%m-%d"
            )
            records.append(
                {
                    "date": dt_str,
                    "actual": round(actual_c, 2),
                    "predicted": pred_px,
                    "low_p10": low_px,
                    "high_p90": high_px,
                    "hit_direction": hit_dir,
                }
            )

        pos = batch_end

    return {
        "window_days": len(records),
        "directional_accuracy_pct": round(100.0 * float(np.mean(hits)), 1),
        "mae": round(float(np.mean(abs_errs)), 2),
        "mape_pct": round(100.0 * float(np.mean(apes)), 2),
        "band_coverage_pct": round(100.0 * float(np.mean(in_bands)), 1),
        "recent_predictions": records[-14:],
    }


def _extract_top_features(model: LGBMRegressor, top_k: int = 5) -> list[dict[str, Any]]:
    """Extract Top K features from LightGBM feature_importances_ with Thai+EN labels."""
    importances = np.asarray(model.feature_importances_, dtype=np.float64)
    total = float(np.sum(importances))
    if not np.isfinite(total) or total <= 0.0:
        default_feats = FEATURE_NAMES[:top_k]
        pct = round(100.0 / len(default_feats), 1)
        return [
            {"name": name, "label_th": FEATURE_LABELS_TH[name], "importance_pct": pct}
            for name in default_feats
        ]

    order = np.argsort(importances)[::-1][:top_k]
    top_list: list[dict[str, Any]] = []
    for idx in order:
        i = int(idx)
        name = FEATURE_NAMES[i]
        pct = round(100.0 * float(importances[i]) / total, 1)
        top_list.append(
            {
                "name": name,
                "label_th": FEATURE_LABELS_TH[name],
                "importance_pct": pct,
            }
        )
    return top_list


def _compute_confidence_score(
    lgbm_p50_ret: float,
    ridge_ret: float,
    low_ret: float,
    high_ret: float,
    atr_pct: float,
    directional_accuracy_pct: float,
) -> float:
    """Compute 0-100 confidence combining model agreement, backtest accuracy, and band tightness."""
    safe_atr = max(float(atr_pct) if np.isfinite(atr_pct) else 0.015, 0.003)

    # 1. Model agreement (LGBM P50 vs Ridge)
    diff_ratio = abs(lgbm_p50_ret - ridge_ret) / safe_atr
    same_sign = (lgbm_p50_ret >= 0 and ridge_ret >= 0) or (lgbm_p50_ret < 0 and ridge_ret < 0)
    agreement = 100.0 * float(np.exp(-0.85 * diff_ratio))
    if not same_sign:
        agreement *= 0.72

    # 2. Backtest directional accuracy contribution
    bt_score = float(np.clip((directional_accuracy_pct - 25.0) * 1.45, 20.0, 95.0))

    # 3. Prediction interval tightness relative to ATR
    band_width = max(high_ret - low_ret, 1e-6)
    width_ratio = band_width / safe_atr
    tightness = float(np.clip(100.0 - 16.0 * max(0.0, width_ratio - 0.8), 20.0, 95.0))

    score = 0.40 * agreement + 0.35 * bt_score + 0.25 * tightness
    return round(float(np.clip(score, 15.0, 95.0)), 1)


def _fallback_forecast(symbol: str, current_price: float, atr_pct: float) -> dict[str, Any]:
    """Safe statistical fallback if historical series is too short (< 45 daily bars)."""
    cur = round(float(current_price) if np.isfinite(current_price) and current_price > 0 else 100.0, 2)
    safe_atr = max(float(atr_pct) if np.isfinite(atr_pct) else 0.015, 0.005)
    low_px = round(max(cur * (1.0 - 1.2 * safe_atr), 0.01), 2)
    high_px = round(cur * (1.0 + 1.2 * safe_atr), 2)
    return {
        "symbol": symbol.upper(),
        "horizon": "1D",
        "current_price": cur,
        "predicted_close": cur,
        "predicted_return_pct": 0.0,
        "range_low_p10": low_px,
        "range_high_p90": high_px,
        "direction": "Neutral",
        "confidence_score": 40.0,
        "regime": {
            "state": "Sideways / High-Vol",
            "label_th": REGIME_LABELS_TH["Sideways / High-Vol"],
            "volatility_pct": round(safe_atr * 100.0, 2),
        },
        "model_breakdown": {
            "lgbm_p10_price": low_px,
            "lgbm_p50_price": cur,
            "lgbm_p90_price": high_px,
            "ridge_price": cur,
            "ensemble_weights": {"lgbm": 0.7, "ridge": 0.3},
        },
        "backtest_metrics": {
            "window_days": 0,
            "directional_accuracy_pct": 50.0,
            "mae": 0.0,
            "mape_pct": 0.0,
            "band_coverage_pct": 80.0,
            "recent_predictions": [],
        },
        "top_features": [
            {"name": name, "label_th": FEATURE_LABELS_TH[name], "importance_pct": 20.0}
            for name in FEATURE_NAMES[:5]
        ],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "disclaimer": DISCLAIMER_TH,
    }


def generate_1d_forecast(df_daily: Any, current_price: float, symbol: str) -> dict[str, Any]:
    """Generate 1-Day ML Ensemble Forecast, HMM Market Regime, and 60-day Walk-Forward Backtest."""
    sym = (symbol or "BTC").upper().strip()
    ohlcv = _extract_ohlcv(df_daily)
    times = ohlcv["time"]
    close = ohlcv["close"]
    n = len(close)

    if n < 45:
        cur = float(current_price) if np.isfinite(current_price) and current_price > 0 else (
            float(close[-1]) if n > 0 else 100.0
        )
        return _fallback_forecast(sym, cur, 0.015)

    cur = float(current_price)
    if not np.isfinite(cur) or cur <= 0.0:
        cur = float(close[-1])

    # Build strictly causal features
    X_full, ret_1d, vol_10, atr_14_pct = _build_features(ohlcv)

    # Target y[t] = log(close[t+1] / close[t]) for t in 0..n-2
    y_full = np.log(close[1:] / close[:-1])

    # Valid labeled training rows (strictly finite, after 25-bar warmup)
    warmup = 25
    row_finite = np.all(np.isfinite(X_full[:-1]), axis=1) & np.isfinite(y_full)
    row_finite[:warmup] = False
    valid_indices = np.flatnonzero(row_finite)

    if len(valid_indices) < 25:
        latest_atr_pct = float(atr_14_pct[-1]) if np.isfinite(atr_14_pct[-1]) else 0.015
        return _fallback_forecast(sym, cur, latest_atr_pct)

    X_labeled = X_full[valid_indices]
    y_labeled = y_full[valid_indices]

    # Latest feature vector (at bar n-1) for tomorrow's 1D forecast
    x_latest = X_full[-1:].copy()
    if not np.all(np.isfinite(x_latest)):
        x_latest = np.nan_to_num(x_latest, nan=0.0, posinf=0.0, neginf=0.0)

    # 1. HMM Market Regime detection
    regime = _detect_market_regime(ret_1d, vol_10)

    # 2. Walk-Forward Backtest (last 60 days, step-10 expanding window refit, zero lookahead)
    backtest_metrics = _run_walk_forward_backtest(
        X_all=X_labeled,
        y_all=y_labeled,
        close=close,
        times=times,
        atr_pct_all=atr_14_pct,
        valid_indices=valid_indices,
        window_days=60,
        refit_step=10,
    )

    # 3. Fit final ensemble on all labeled samples up to (n-2 -> n-1)
    m_p10, m_p50, m_p90, ridge = _fit_ensemble_models(X_labeled, y_labeled)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lgbm_p10_ret = float(m_p10.predict(x_latest)[0])
        lgbm_p50_ret = float(m_p50.predict(x_latest)[0])
        lgbm_p90_ret = float(m_p90.predict(x_latest)[0])
        ridge_ret = float(ridge.predict(x_latest)[0])

    latest_atr_pct = float(atr_14_pct[-1]) if np.isfinite(atr_14_pct[-1]) else 0.015
    low_ret, pred_ret, high_ret = _blend_and_bound_returns(
        lgbm_p10_ret, lgbm_p50_ret, lgbm_p90_ret, ridge_ret, latest_atr_pct
    )

    predicted_close = round(cur * float(np.exp(pred_ret)), 2)
    range_low_p10 = round(max(cur * float(np.exp(low_ret)), 0.01), 2)
    range_high_p90 = round(cur * float(np.exp(high_ret)), 2)

    # Hard monotonicity guard after 2-decimal rounding
    if range_low_p10 > predicted_close:
        range_low_p10 = round(max(predicted_close - 0.01, 0.01), 2)
    if range_high_p90 < predicted_close:
        range_high_p90 = round(predicted_close + 0.01, 2)

    predicted_return_pct = round(((predicted_close - cur) / cur) * 100.0, 2)
    if predicted_return_pct > 0.15:
        direction = "Bullish"
    elif predicted_return_pct < -0.15:
        direction = "Bearish"
    else:
        direction = "Neutral"

    confidence_score = _compute_confidence_score(
        lgbm_p50_ret=lgbm_p50_ret,
        ridge_ret=ridge_ret,
        low_ret=low_ret,
        high_ret=high_ret,
        atr_pct=latest_atr_pct,
        directional_accuracy_pct=backtest_metrics["directional_accuracy_pct"],
    )

    # Model breakdown prices
    lgbm_p10_px = round(max(cur * float(np.exp(np.clip(lgbm_p10_ret, -0.25, 0.25))), 0.01), 2)
    lgbm_p50_px = round(max(cur * float(np.exp(np.clip(lgbm_p50_ret, -0.25, 0.25))), 0.01), 2)
    lgbm_p90_px = round(max(cur * float(np.exp(np.clip(lgbm_p90_ret, -0.25, 0.25))), 0.01), 2)
    ridge_px = round(max(cur * float(np.exp(np.clip(ridge_ret, -0.25, 0.25))), 0.01), 2)

    top_features = _extract_top_features(m_p50, top_k=5)

    return {
        "symbol": sym,
        "horizon": "1D",
        "current_price": round(cur, 2),
        "predicted_close": predicted_close,
        "predicted_return_pct": predicted_return_pct,
        "range_low_p10": range_low_p10,
        "range_high_p90": range_high_p90,
        "direction": direction,
        "confidence_score": confidence_score,
        "regime": regime,
        "model_breakdown": {
            "lgbm_p10_price": lgbm_p10_px,
            "lgbm_p50_price": lgbm_p50_px,
            "lgbm_p90_price": lgbm_p90_px,
            "ridge_price": ridge_px,
            "ensemble_weights": {"lgbm": 0.7, "ridge": 0.3},
        },
        "backtest_metrics": backtest_metrics,
        "top_features": top_features,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "disclaimer": DISCLAIMER_TH,
    }
