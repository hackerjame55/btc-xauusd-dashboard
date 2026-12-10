"""Pydantic v2 API response schemas for the BTC & XAUUSD Market Intelligence Dashboard."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class Candle(BaseModel):
    """Single OHLCV candlestick bar."""

    time: int
    open: float
    high: float
    low: float
    close: float
    volume: float


class TickerSnapshot(BaseModel):
    """Latest spot/24h ticker snapshot for an asset."""

    symbol: str
    name: str
    pair: str
    price: float
    change_24h: float
    change_24h_pct: float
    high_24h: float
    low_24h: float
    volume_24h: float
    source: str
    is_fallback: bool
    updated_at: str


class SRLevel(BaseModel):
    """Support or resistance price level with confluence metadata."""

    label: str
    price: float
    type: str = "support"
    strength: str = "Moderate"
    score: float = 0.0
    touches: int = 1
    distance_pct: float = 0.0
    methods: list[str] = Field(default_factory=list)


class SupportResistanceResult(BaseModel):
    """Complete multi-method Support & Resistance analysis output."""

    resistances: list[SRLevel] = Field(default_factory=list)
    supports: list[SRLevel] = Field(default_factory=list)
    pivots: dict[str, float] = Field(default_factory=dict)
    emas: dict[str, Optional[float]] = Field(default_factory=dict)
    atr14: float = 0.0


class RegimeInfo(BaseModel):
    """Hidden Markov Model (HMM) market regime state."""

    state: str
    label_th: str
    volatility_pct: float


class ModelBreakdown(BaseModel):
    """Individual model predictions and ensemble blending weights."""

    lgbm_p10_price: float
    lgbm_p50_price: float
    lgbm_p90_price: float
    ridge_price: float
    ensemble_weights: dict[str, float] = Field(default_factory=dict)


class BacktestPoint(BaseModel):
    """Single walk-forward out-of-sample backtest prediction."""

    date: str
    actual: float
    predicted: float
    low_p10: float
    high_p90: float
    hit_direction: bool


class BacktestMetrics(BaseModel):
    """Walk-forward backtest performance summary."""

    window_days: int
    directional_accuracy_pct: float
    mae: float
    mape_pct: float
    band_coverage_pct: float
    recent_predictions: list[BacktestPoint] = Field(default_factory=list)


class FeatureImportanceItem(BaseModel):
    """Single ML feature importance entry."""

    name: str
    label_th: str
    importance_pct: float


class ForecastResult(BaseModel):
    """Full 1-day ML forecast payload."""

    symbol: str
    horizon: str = "1D"
    current_price: float
    predicted_close: float
    predicted_return_pct: float
    range_low_p10: float
    range_high_p90: float
    direction: str
    confidence_score: float
    regime: RegimeInfo
    model_breakdown: ModelBreakdown
    backtest_metrics: BacktestMetrics
    top_features: list[FeatureImportanceItem] = Field(default_factory=list)
    generated_at: str
    disclaimer: str


class ForecastSummary(BaseModel):
    """Compact forecast summary used inside OverviewAssetCard."""

    predicted_close: float
    predicted_return_pct: float
    range_low_p10: float
    range_high_p90: float
    direction: str
    confidence_score: float
    regime: RegimeInfo


class NewsItem(BaseModel):
    """Single processed news headline (Thai localized) with sentiment and tags."""

    id: str
    title: str
    title_en: str = ""
    url: str
    source: str
    published_at: str
    published_ts: int
    asset_tags: list[str] = Field(default_factory=list)
    sentiment: str
    sentiment_score: float
    impact_tags: list[str] = Field(default_factory=list)
    summary: str = ""
    is_translated: bool = True
    ff_metrics: Optional[dict[str, Any]] = None


class ForexFactoryEvent(BaseModel):
    """Important economic calendar event from ForexFactory localized & evaluated in Thai."""

    id: str
    title: str
    title_en: str
    country: str
    impact: str
    impact_th: str
    event_at: str
    event_ts: int
    time_th: str
    actual: str = ""
    forecast: str = ""
    previous: str = ""
    is_today: bool = False
    evaluation_sentiment: str = "Neutral"
    evaluation_score: float = 0.0
    evaluation_mode: str = "pending"
    evaluation_summary_th: str = ""
    affected_assets: list[str] = Field(default_factory=list)
    impact_note_th: str = ""
    url: str = "https://www.forexfactory.com/calendar"


class TodayForexFactorySummary(BaseModel):
    """Aggregated macro evaluation of today's ForexFactory economic numbers."""

    date_th: str = ""
    total: int = 0
    released_count: int = 0
    upcoming_count: int = 0
    high_impact_today: int = 0
    bullish: int = 0
    bearish: int = 0
    neutral: int = 0
    score: float = 0.0
    label: str = "Neutral"
    summary_th: str = ""


class SentimentSummaryItem(BaseModel):
    """Aggregated sentiment score and counts for a news category."""

    score: float
    label: str
    bullish: int
    bearish: int
    neutral: int
    total: int


class BuySellPressureComponents(BaseModel):
    """Breakdown metrics for real-time Buy/Sell Pressure."""

    candle_pressure_pct: float
    volume_buy_pct: float
    rsi_1h: float
    taker_buy_pct: Optional[float] = None
    orderbook_bid_pct: Optional[float] = None


class BuySellPressureItem(BaseModel):
    """Real-time Buy vs Sell Pressure indicator for an asset."""

    symbol: str
    pair: str
    price: float
    change_24h_pct: float
    buy_pct: float
    sell_pct: float
    net_score: float
    status: str
    status_th: str
    components: BuySellPressureComponents
    mode: str
    updated_at: str


class NewsResponse(BaseModel):
    """Response payload for GET /api/news."""

    items: list[NewsItem] = Field(default_factory=list)
    sentiment_summary: dict[str, SentimentSummaryItem] = Field(default_factory=dict)
    economic_calendar: list[ForexFactoryEvent] = Field(default_factory=list)
    today_ff_summary: Optional[TodayForexFactorySummary] = None
    market_pressure: dict[str, BuySellPressureItem] = Field(default_factory=dict)
    high_impact_count: int = 0
    calendar_is_fallback: bool = False
    is_fallback: bool = False
    updated_at: str


class OverviewAssetCard(BaseModel):
    """Dual-asset overview card combining ticker, S/R, forecast, and sentiment."""

    ticker: TickerSnapshot
    nearest_support: Optional[SRLevel] = None
    nearest_resistance: Optional[SRLevel] = None
    forecast_summary: ForecastSummary
    news_sentiment: SentimentSummaryItem


class OverviewResponse(BaseModel):
    """Response payload for GET /api/overview."""

    assets: dict[str, OverviewAssetCard]
    updated_at: str


class AssetDashboardResponse(BaseModel):
    """Response payload for GET /api/asset/{symbol}."""

    symbol: str
    timeframe: str
    ticker: TickerSnapshot
    candles: list[Candle] = Field(default_factory=list)
    ema_series: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    support_resistance: SupportResistanceResult
    forecast: ForecastResult
    data_source: str
    is_fallback: bool = False
    updated_at: str


class HealthResponse(BaseModel):
    """Response payload for GET /api/health."""

    status: str = "ok"
    timestamp: str
    cache: dict[str, Any] = Field(default_factory=dict)
