/* ==========================================================================
   Quant Terminal — BTC/USD & XAU/USD Frontend Application
   Institutional Dark Trading Terminal (Thai + English Trading Terms)
   ========================================================================== */

(function () {
  'use strict';

  const REFRESH_INTERVAL_SEC = 60;
  const FETCH_TIMEOUT_MS = 25000;

  const state = {
    activeTab: 'market',
    activeAsset: 'BTC',
    activeTimeframe: '1d',
    layers: {
      sr: true,
      ema: true,
      forecast: true,
    },
    newsAssetFilter: 'ALL',
    newsSentimentFilter: 'ALL',
    ffFilter: 'ALL',
    showOriginalEn: false,
    autoRefreshPaused: false,
    countdown: REFRESH_INTERVAL_SEC,
    isRefreshing: false,
    overviewData: null,
    assetData: null,
    newsData: null,
    reqSeq: {
      overview: 0,
      asset: 0,
      news: 0,
    },
  };

  // Chart controller references
  const chartCtx = {
    mode: 'none', // 'tv' | 'fallback' | 'none'
    tvChart: null,
    candleSeries: null,
    volumeSeries: null,
    ema20Series: null,
    ema50Series: null,
    ema200Series: null,
    priceLines: [],
    resizeObserver: null,
    lastCandles: [],
  };

  // =========================================================================
  // Formatting & Normalization Helpers
  // =========================================================================

  function isFiniteNum(v) {
    return typeof v === 'number' && Number.isFinite(v);
  }

  function toNum(v, fallback) {
    if (typeof v === 'number' && Number.isFinite(v)) return v;
    if (typeof v === 'string' && v.trim() !== '') {
      const n = Number(v);
      if (Number.isFinite(n)) return n;
    }
    return fallback !== undefined ? fallback : null;
  }

  function formatPrice(val, symbol) {
    const n = toNum(val);
    if (n === null) return '--';
    const abs = Math.abs(n);
    let decimals = 2;
    if (symbol === 'BTC' && abs >= 1000) decimals = 2;
    else if (abs < 1) decimals = 4;
    else if (abs < 10) decimals = 3;
    return (
      '$' +
      n.toLocaleString('en-US', {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals,
      })
    );
  }

  function formatSignedPrice(val, symbol) {
    const n = toNum(val);
    if (n === null) return '--';
    const sign = n > 0 ? '+' : n < 0 ? '-' : '';
    return sign + formatPrice(Math.abs(n), symbol);
  }

  function formatPct(val, showSign) {
    const n = toNum(val);
    if (n === null) return '--';
    const sign = showSign && n > 0 ? '+' : '';
    return sign + n.toFixed(2) + '%';
  }

  function formatCompactVolume(val) {
    const n = toNum(val);
    if (n === null) return '--';
    const abs = Math.abs(n);
    if (abs >= 1e9) return (n / 1e9).toFixed(2) + 'B';
    if (abs >= 1e6) return (n / 1e6).toFixed(2) + 'M';
    if (abs >= 1e3) return (n / 1e3).toFixed(2) + 'K';
    return n.toFixed(2);
  }

  function formatTimeHMS(isoOrDate) {
    if (!isoOrDate) return '--:--:--';
    const d = isoOrDate instanceof Date ? isoOrDate : new Date(isoOrDate);
    if (Number.isNaN(d.getTime())) return '--:--:--';
    return d.toLocaleTimeString('th-TH', {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      hour12: false,
    });
  }

  function formatRelativeThaiTime(publishedAt, publishedTs) {
    let tsMs = null;
    const rawTs = toNum(publishedTs);
    if (rawTs !== null) {
      tsMs = rawTs > 1e11 ? rawTs : rawTs * 1000;
    } else if (publishedAt) {
      const parsed = Date.parse(publishedAt);
      if (!Number.isNaN(parsed)) tsMs = parsed;
    }
    if (tsMs === null) return 'ไม่ระบุเวลา';

    const diffSec = Math.max(0, Math.floor((Date.now() - tsMs) / 1000));
    if (diffSec < 60) return 'เมื่อสักครู่';
    const diffMin = Math.floor(diffSec / 60);
    if (diffMin < 60) return diffMin + ' นาทีที่แล้ว';
    const diffHr = Math.floor(diffMin / 60);
    if (diffHr < 24) return diffHr + ' ชม.ที่แล้ว';
    const diffDay = Math.floor(diffHr / 24);
    if (diffDay < 30) return diffDay + ' วันที่แล้ว';
    const d = new Date(tsMs);
    return d.toLocaleDateString('th-TH', { day: 'numeric', month: 'short' });
  }

  function sanitizeUrl(url) {
    if (typeof url !== 'string') return '#';
    const trimmed = url.trim();
    try {
      const parsed = new URL(trimmed, window.location.origin);
      if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
        return parsed.href;
      }
    } catch (_err) {
      return '#';
    }
    return '#';
  }

  function normalizeDirection(dir) {
    const s = String(dir || '').trim().toLowerCase();
    if (s.includes('bull') || s === 'up' || s === 'positive' || s.includes('ขาขึ้น')) {
      return { key: 'Bullish', label: 'Bullish', arrow: '▲', cls: 'dir-bull', textCls: 'text-bull' };
    }
    if (s.includes('bear') || s === 'down' || s === 'negative' || s.includes('ขาลง')) {
      return { key: 'Bearish', label: 'Bearish', arrow: '▼', cls: 'dir-bear', textCls: 'text-bear' };
    }
    return { key: 'Neutral', label: 'Neutral', arrow: '◆', cls: 'dir-neutral', textCls: 'text-neutral' };
  }

  function normalizeConfidence(val) {
    const n = toNum(val);
    if (n === null) return null;
    if (n > 0 && n <= 1) return Math.round(n * 1000) / 10;
    return Math.max(0, Math.min(100, Math.round(n * 10) / 10));
  }

  function normalizeStrength(level) {
    const raw = level ? level.strength : null;
    const scoreHint = toNum(level && (level.strength_score !== undefined ? level.strength_score : level.score));
    if (typeof raw === 'number' && Number.isFinite(raw)) {
      const pct = raw <= 1 ? Math.round(raw * 100) : Math.round(Math.max(5, Math.min(100, raw)));
      if (pct >= 70) return { label: 'Strong', cls: 'strength-strong', pct: pct };
      if (pct >= 40) return { label: 'Moderate', cls: 'strength-moderate', pct: pct };
      return { label: 'Watch', cls: 'strength-watch', pct: Math.max(20, pct) };
    }
    const s = String(raw || '').trim().toLowerCase();
    if (s.includes('strong') || s.includes('high') || s.includes('แข็ง')) {
      return { label: 'Strong', cls: 'strength-strong', pct: scoreHint !== null ? Math.min(100, Math.max(70, scoreHint)) : 88 };
    }
    if (s.includes('mod') || s.includes('med') || s.includes('กลาง')) {
      return { label: 'Moderate', cls: 'strength-moderate', pct: scoreHint !== null ? Math.min(75, Math.max(40, scoreHint)) : 60 };
    }
    return { label: 'Watch', cls: 'strength-watch', pct: scoreHint !== null ? Math.min(45, Math.max(18, scoreHint)) : 32 };
  }

  function normalizeSentimentScore(bucket) {
    if (!bucket) return 0;
    const score = toNum(bucket.score, 0);
    return Math.max(-100, Math.min(100, Math.round(score)));
  }

  function normalizeTimestampSec(t) {
    if (typeof t === 'number' && Number.isFinite(t)) {
      return t > 1e11 ? Math.floor(t / 1000) : Math.floor(t);
    }
    if (typeof t === 'string') {
      const asNum = Number(t);
      if (Number.isFinite(asNum)) {
        return asNum > 1e11 ? Math.floor(asNum / 1000) : Math.floor(asNum);
      }
      const parsed = Date.parse(t);
      if (!Number.isNaN(parsed)) return Math.floor(parsed / 1000);
    }
    return null;
  }

  function normalizeCandles(rawCandles) {
    if (!Array.isArray(rawCandles)) return [];
    const byTime = new Map();
    for (let i = 0; i < rawCandles.length; i++) {
      const c = rawCandles[i];
      if (!c) continue;
      const time = normalizeTimestampSec(c.time);
      const open = toNum(c.open);
      const high = toNum(c.high);
      const low = toNum(c.low);
      const close = toNum(c.close);
      const volume = toNum(c.volume, 0);
      if (time === null || open === null || high === null || low === null || close === null) continue;
      byTime.set(time, { time, open, high, low, close, volume });
    }
    return Array.from(byTime.values()).sort(function (a, b) {
      return a.time - b.time;
    });
  }

  function normalizeEmaPoints(rawSeries, candles) {
    if (!Array.isArray(rawSeries) || rawSeries.length === 0) return [];
    const byTime = new Map();
    const first = rawSeries.find(function (x) {
      return x !== null && x !== undefined;
    });
    if (first === undefined) return [];

    if (typeof first === 'object') {
      for (let i = 0; i < rawSeries.length; i++) {
        const pt = rawSeries[i];
        if (!pt) continue;
        const time = normalizeTimestampSec(pt.time);
        const value = toNum(pt.value !== undefined ? pt.value : pt.price);
        if (time !== null && value !== null) {
          byTime.set(time, { time, value });
        }
      }
    } else if (Array.isArray(candles)) {
      // Parallel numeric array aligned with candles
      const len = Math.min(rawSeries.length, candles.length);
      for (let i = 0; i < len; i++) {
        const value = toNum(rawSeries[i]);
        if (value !== null && candles[i]) {
          byTime.set(candles[i].time, { time: candles[i].time, value });
        }
      }
    }
    return Array.from(byTime.values()).sort(function (a, b) {
      return a.time - b.time;
    });
  }

  // =========================================================================
  // XSS-Safe DOM Builder Helper
  // =========================================================================

  function el(tag, props, children) {
    const node = document.createElement(tag);
    if (props) {
      const keys = Object.keys(props);
      for (let i = 0; i < keys.length; i++) {
        const k = keys[i];
        const v = props[k];
        if (v === undefined || v === null) continue;
        if (k === 'className') node.className = v;
        else if (k === 'text') node.textContent = String(v);
        else if (k === 'style' && typeof v === 'object') {
          Object.assign(node.style, v);
        } else if (k.startsWith('data-') || k.startsWith('aria-') || k === 'title' || k === 'href' || k === 'target' || k === 'rel' || k === 'role') {
          node.setAttribute(k, String(v));
        } else {
          node[k] = v;
        }
      }
    }
    if (children !== undefined && children !== null) {
      const list = Array.isArray(children) ? children : [children];
      for (let i = 0; i < list.length; i++) {
        const child = list[i];
        if (child === null || child === undefined || child === false) continue;
        if (typeof child === 'string' || typeof child === 'number') {
          node.appendChild(document.createTextNode(String(child)));
        } else {
          node.appendChild(child);
        }
      }
    }
    return node;
  }

  function clearNode(node) {
    while (node && node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  // =========================================================================
  // Network Layer
  // =========================================================================

  async function fetchJson(url) {
    const controller = new AbortController();
    const timer = setTimeout(function () {
      controller.abort();
    }, FETCH_TIMEOUT_MS);

    try {
      const res = await fetch(url, {
        headers: { Accept: 'application/json' },
        signal: controller.signal,
      });
      if (!res.ok) {
        let detail = 'HTTP ' + res.status;
        try {
          const errJson = await res.json();
          if (errJson && errJson.detail) detail = String(errJson.detail);
        } catch (_e) {
          // ignore body parse failure
        }
        throw new Error(detail);
      }
      return await res.json();
    } catch (err) {
      if (err && err.name === 'AbortError') {
        throw new Error('หมดเวลาการเชื่อมต่อเซิร์ฟเวอร์ (Request Timeout)');
      }
      throw err;
    } finally {
      clearTimeout(timer);
    }
  }

  function showErrorBanner(message) {
    const banner = document.getElementById('error-banner');
    const msgEl = document.getElementById('error-banner-message');
    if (msgEl) msgEl.textContent = message;
    if (banner) banner.classList.remove('is-hidden');
  }

  function hideErrorBanner() {
    const banner = document.getElementById('error-banner');
    if (banner) banner.classList.add('is-hidden');
  }

  // =========================================================================
  // Header & Status Updates
  // =========================================================================

  function updateHeaderStatus() {
    const pill = document.getElementById('live-status-pill');
    const text = document.getElementById('live-status-text');
    const updatedEl = document.getElementById('header-updated-at');

    const anyFallback = Boolean(
      (state.assetData && state.assetData.is_fallback) ||
      (state.overviewData &&
        state.overviewData.assets &&
        ((state.overviewData.assets.BTC && state.overviewData.assets.BTC.ticker && state.overviewData.assets.BTC.ticker.is_fallback) ||
          (state.overviewData.assets.XAUUSD && state.overviewData.assets.XAUUSD.ticker && state.overviewData.assets.XAUUSD.ticker.is_fallback)))
    );

    if (pill && text) {
      pill.classList.remove('is-fallback', 'is-paused');
      if (state.autoRefreshPaused) {
        pill.classList.add('is-paused');
        text.textContent = 'PAUSED';
      } else if (anyFallback) {
        pill.classList.add('is-fallback');
        text.textContent = 'FALLBACK';
      } else {
        text.textContent = 'LIVE';
      }
    }

    const ts =
      (state.assetData && state.assetData.updated_at) ||
      (state.overviewData && state.overviewData.updated_at) ||
      new Date();
    if (updatedEl) {
      updatedEl.textContent = formatTimeHMS(ts);
    }
  }

  function syncActiveAssetUI() {
    document.querySelectorAll('[data-asset-switch]').forEach(function (btn) {
      const isAct = btn.getAttribute('data-asset-switch') === state.activeAsset;
      btn.classList.toggle('is-active', isAct);
      btn.setAttribute('aria-pressed', isAct ? 'true' : 'false');
    });

    document.querySelectorAll('[data-asset-card]').forEach(function (card) {
      const isAct = card.getAttribute('data-asset-card') === state.activeAsset;
      card.classList.toggle('is-active', isAct);
    });

    // Re-render overview active tag badges if data already present
    if (state.overviewData) {
      renderOverview(state.overviewData);
    }
  }

  function syncTimeframeUI() {
    document.querySelectorAll('[data-tf]').forEach(function (btn) {
      const isAct = btn.getAttribute('data-tf') === state.activeTimeframe;
      btn.classList.toggle('is-active', isAct);
    });
    const badge = document.getElementById('sr-timeframe-badge');
    if (badge) badge.textContent = 'TF: ' + state.activeTimeframe.toUpperCase();
  }

  // =========================================================================
  // Overview Strip Renderer
  // =========================================================================

  function renderOverview(data) {
    if (!data || !data.assets) return;
    ['BTC', 'XAUUSD'].forEach(function (sym) {
      const cardData = data.assets[sym];
      const sk = document.querySelector('[data-skeleton="overview-' + sym + '"]');
      const body = document.getElementById('overview-body-' + sym);
      if (!body) return;
      if (sk) sk.classList.add('is-hidden');
      clearNode(body);

      if (!cardData || !cardData.ticker) {
        body.appendChild(el('div', { className: 'empty-state', text: 'ยังไม่มีข้อมูลสำหรับ ' + sym }));
        return;
      }

      const t = cardData.ticker;
      const isBtc = sym === 'BTC';
      const isActive = state.activeAsset === sym;
      const chg = toNum(t.change_24h, 0);
      const chgPct = toNum(t.change_24h_pct, 0);
      const chgCls = chgPct > 0.001 ? 'change-up' : chgPct < -0.001 ? 'change-down' : 'change-flat';
      const chgArrow = chgPct > 0.001 ? '▲' : chgPct < -0.001 ? '▼' : '•';

      // Top row
      const badges = [
        el('span', { className: 'source-pill', text: t.source || 'Market Feed' }),
      ];
      if (t.is_fallback) {
        badges.push(el('span', { className: 'fallback-badge', title: 'ใช้ข้อมูลสำรองชั่วคราวเนื่องจากแหล่งหลักขัดข้อง', text: '⚠ Fallback' }));
      }

      const pairTitleChildren = [t.pair || (isBtc ? 'BTC/USD' : 'XAU/USD')];
      if (isActive) {
        pairTitleChildren.push(
          el('span', {
            className: 'active-tag ' + (isBtc ? 'active-tag-btc' : 'active-tag-gold'),
            text: 'กำลังดูอยู่',
          })
        );
      }

      const topRow = el('div', { className: 'ov-top-row' }, [
        el('div', { className: 'ov-identity' }, [
          el('div', { className: 'ov-icon ' + (isBtc ? 'ov-icon-btc' : 'ov-icon-gold'), text: isBtc ? '₿' : 'Au' }),
          el('div', null, [
            el('div', { className: 'ov-pair' }, pairTitleChildren),
            el('div', { className: 'ov-name', text: t.name || (isBtc ? 'Bitcoin Spot' : 'Gold Spot (XAU/USD)') }),
          ]),
        ]),
        el('div', { className: 'ov-badges' }, badges),
      ]);

      // Price row
      const priceRow = el('div', { className: 'ov-price-row' }, [
        el('div', { className: 'ov-price-main' }, [
          el('span', { className: 'ov-price mono-num', text: formatPrice(t.price, sym) }),
          el('span', {
            className: 'ov-change-pill mono-num ' + chgCls,
            text: chgArrow + ' ' + formatSignedPrice(chg, sym) + ' (' + formatPct(chgPct, true) + ')',
          }),
        ]),
        el('div', { className: 'ov-hl-meta mono-num' }, [
          el('span', null, ['24H H: ', el('strong', { text: formatPrice(t.high_24h, sym) })]),
          el('span', null, ['L: ', el('strong', { text: formatPrice(t.low_24h, sym) })]),
        ]),
      ]);

      // 4 Telemetry Cells
      const sup = cardData.nearest_support;
      const res = cardData.nearest_resistance;
      const fc = cardData.forecast_summary;
      const sent = cardData.news_sentiment;

      const supCell = el('div', { className: 'ov-metric-cell' }, [
        el('div', { className: 'ov-metric-label' }, [
          el('span', { text: 'แนวรับใกล้สุด' }),
          el('span', { className: 'text-bull mono-num', text: sup && sup.label ? sup.label : 'S1' }),
        ]),
        el('div', { className: 'ov-metric-val mono-num text-bull', text: sup ? formatPrice(sup.price, sym) : '--' }),
        el('div', {
          className: 'ov-metric-sub mono-num',
          text: sup ? formatPct(sup.distance_pct, true) + ' · ' + (sup.touches || 0) + ' สัมผัส' : 'ไม่พบแนวรับ',
        }),
      ]);

      const resCell = el('div', { className: 'ov-metric-cell' }, [
        el('div', { className: 'ov-metric-label' }, [
          el('span', { text: 'แนวต้านใกล้สุด' }),
          el('span', { className: 'text-bear mono-num', text: res && res.label ? res.label : 'R1' }),
        ]),
        el('div', { className: 'ov-metric-val mono-num text-bear', text: res ? formatPrice(res.price, sym) : '--' }),
        el('div', {
          className: 'ov-metric-sub mono-num',
          text: res ? formatPct(res.distance_pct, true) + ' · ' + (res.touches || 0) + ' สัมผัส' : 'ไม่พบแนวต้าน',
        }),
      ]);

      const fcDir = normalizeDirection(fc && fc.direction);
      const fcCell = el('div', { className: 'ov-metric-cell' }, [
        el('div', { className: 'ov-metric-label' }, [
          el('span', { text: 'พยากรณ์ +1D' }),
          el('span', { className: fcDir.textCls, text: fcDir.arrow + ' ' + fcDir.label }),
        ]),
        el('div', { className: 'ov-metric-val mono-num', text: fc ? formatPrice(fc.predicted_close, sym) : '--' }),
        el('div', { className: 'ov-metric-sub mono-num' }, [
          el('span', { className: fcDir.textCls, text: fc ? formatPct(fc.predicted_return_pct, true) : '--' }),
          fc && fc.regime && fc.regime.label_th
            ? el('span', { text: '· ' + fc.regime.label_th })
            : null,
        ]),
      ]);

      const sentDir = normalizeDirection(sent && sent.label);
      const sentScore = normalizeSentimentScore(sent);
      const sentCell = el('div', { className: 'ov-metric-cell' }, [
        el('div', { className: 'ov-metric-label' }, [
          el('span', { text: 'อารมณ์ข่าว' }),
          el('span', { className: sentDir.textCls, text: sentDir.label }),
        ]),
        el('div', {
          className: 'ov-metric-val mono-num ' + sentDir.textCls,
          text: (sentScore > 0 ? '+' : '') + sentScore + ' / 100',
        }),
        el('div', {
          className: 'ov-metric-sub mono-num',
          text: sent ? '▲' + (sent.bullish || 0) + '  ▼' + (sent.bearish || 0) + '  (' + (sent.total || 0) + ')' : '0 ข่าว',
        }),
      ]);

      const metricsGrid = el('div', { className: 'ov-metrics-grid' }, [supCell, resCell, fcCell, sentCell]);

      body.appendChild(topRow);
      body.appendChild(priceRow);
      body.appendChild(metricsGrid);
    });
  }

  // =========================================================================
  // Interactive Candlestick Chart (Lightweight Charts v4 + Offline Canvas Fallback)
  // =========================================================================

  function updateOhlcReadout(candle, symbol) {
    const oEl = document.getElementById('ohlc-o');
    const hEl = document.getElementById('ohlc-h');
    const lEl = document.getElementById('ohlc-l');
    const cEl = document.getElementById('ohlc-c');
    const vEl = document.getElementById('ohlc-v');

    if (!candle) {
      if (oEl) oEl.textContent = '--';
      if (hEl) hEl.textContent = '--';
      if (lEl) lEl.textContent = '--';
      if (cEl) cEl.textContent = '--';
      if (vEl) vEl.textContent = '--';
      return;
    }

    const isUp = candle.close >= candle.open;
    const colorCls = isUp ? 'text-bull' : 'text-bear';
    if (oEl) oEl.textContent = formatPrice(candle.open, symbol);
    if (hEl) hEl.textContent = formatPrice(candle.high, symbol);
    if (lEl) lEl.textContent = formatPrice(candle.low, symbol);
    if (cEl) {
      cEl.textContent = formatPrice(candle.close, symbol);
      cEl.className = colorCls;
    }
    if (vEl) vEl.textContent = formatCompactVolume(candle.volume);
  }

  function ensureTvChart() {
    const hasLib =
      typeof window.LightweightCharts !== 'undefined' &&
      typeof window.LightweightCharts.createChart === 'function';

    const tvContainer = document.getElementById('tv-chart-container');
    const fallbackCanvas = document.getElementById('fallback-chart-canvas');
    const fallbackNote = document.getElementById('chart-fallback-note');

    if (!hasLib) {
      chartCtx.mode = 'fallback';
      if (tvContainer) tvContainer.classList.add('is-hidden');
      if (fallbackCanvas) fallbackCanvas.classList.remove('is-hidden');
      if (fallbackNote) fallbackNote.classList.remove('is-hidden');
      setupResizeObserver();
      return false;
    }

    if (chartCtx.tvChart) return true;

    chartCtx.mode = 'tv';
    if (tvContainer) tvContainer.classList.remove('is-hidden');
    if (fallbackCanvas) fallbackCanvas.classList.add('is-hidden');
    if (fallbackNote) fallbackNote.classList.add('is-hidden');

    const rect = tvContainer.getBoundingClientRect();
    const chart = window.LightweightCharts.createChart(tvContainer, {
      width: Math.max(300, Math.floor(rect.width || 800)),
      height: Math.max(280, Math.floor(rect.height || 460)),
      layout: {
        background: { type: 'solid', color: '#0A101B' },
        textColor: '#94A3B8',
        fontFamily: "'JetBrains Mono', 'Inter', monospace",
        fontSize: 11,
      },
      grid: {
        vertLines: { color: 'rgba(255, 255, 255, 0.04)' },
        horzLines: { color: 'rgba(255, 255, 255, 0.045)' },
      },
      crosshair: {
        mode: window.LightweightCharts.CrosshairMode ? window.LightweightCharts.CrosshairMode.Normal : 0,
        vertLine: {
          color: 'rgba(148, 163, 184, 0.45)',
          width: 1,
          style: 2,
          labelBackgroundColor: '#1E293B',
        },
        horzLine: {
          color: 'rgba(148, 163, 184, 0.45)',
          width: 1,
          style: 2,
          labelBackgroundColor: '#1E293B',
        },
      },
      rightPriceScale: {
        borderColor: 'rgba(255, 255, 255, 0.08)',
        scaleMargins: { top: 0.08, bottom: 0.24 },
      },
      timeScale: {
        borderColor: 'rgba(255, 255, 255, 0.08)',
        timeVisible: true,
        secondsVisible: false,
      },
    });

    const candleSeries = chart.addCandlestickSeries({
      upColor: '#10B981',
      downColor: '#F43F5E',
      borderVisible: false,
      wickUpColor: '#10B981',
      wickDownColor: '#F43F5E',
    });

    const volumeSeries = chart.addHistogramSeries({
      priceFormat: { type: 'volume' },
      priceScaleId: '',
    });
    volumeSeries.priceScale().applyOptions({
      scaleMargins: { top: 0.8, bottom: 0 },
    });

    const ema20Series = chart.addLineSeries({
      color: '#38BDF8',
      lineWidth: 1.5,
      priceLineVisible: false,
      lastValueVisible: false,
      crosshairMarkerVisible: false,
    });

    const ema50Series = chart.addLineSeries({
      color: '#A78BFA',
      lineWidth: 1.5,
      priceLineVisible: false,
      lastValueVisible: false,
      crosshairMarkerVisible: false,
    });

    const ema200Series = chart.addLineSeries({
      color: '#F59E0B',
      lineWidth: 2,
      priceLineVisible: false,
      lastValueVisible: false,
      crosshairMarkerVisible: false,
    });

    chart.subscribeCrosshairMove(function (param) {
      if (!param || !param.time || !param.seriesData) {
        const last = chartCtx.lastCandles[chartCtx.lastCandles.length - 1];
        updateOhlcReadout(last, state.activeAsset);
        return;
      }
      const cData = param.seriesData.get(candleSeries);
      const vData = param.seriesData.get(volumeSeries);
      if (cData && isFiniteNum(cData.open)) {
        updateOhlcReadout(
          {
            open: cData.open,
            high: cData.high,
            low: cData.low,
            close: cData.close,
            volume: vData && isFiniteNum(vData.value) ? vData.value : 0,
          },
          state.activeAsset
        );
      }
    });

    chartCtx.tvChart = chart;
    chartCtx.candleSeries = candleSeries;
    chartCtx.volumeSeries = volumeSeries;
    chartCtx.ema20Series = ema20Series;
    chartCtx.ema50Series = ema50Series;
    chartCtx.ema200Series = ema200Series;

    setupResizeObserver();
    return true;
  }

  function setupResizeObserver() {
    if (chartCtx.resizeObserver) return;
    const stage = document.querySelector('.chart-stage');
    if (!stage || typeof ResizeObserver === 'undefined') return;

    chartCtx.resizeObserver = new ResizeObserver(function (entries) {
      for (let i = 0; i < entries.length; i++) {
        const cr = entries[i].contentRect;
        if (cr.width <= 0 || cr.height <= 0) continue;
        if (chartCtx.mode === 'tv' && chartCtx.tvChart) {
          chartCtx.tvChart.applyOptions({
            width: Math.floor(cr.width),
            height: Math.floor(cr.height),
          });
        } else if (chartCtx.mode === 'fallback' && state.assetData) {
          renderFallbackCanvasChart(state.assetData);
        }
      }
    });
    chartCtx.resizeObserver.observe(stage);
  }

  function clearChartPriceLines() {
    if (!chartCtx.candleSeries || chartCtx.priceLines.length === 0) return;
    for (let i = 0; i < chartCtx.priceLines.length; i++) {
      try {
        chartCtx.candleSeries.removePriceLine(chartCtx.priceLines[i]);
      } catch (_e) {
        // ignore already removed
      }
    }
    chartCtx.priceLines = [];
  }

  function applyChartLayers(assetData) {
    if (!assetData) return;

    if (chartCtx.mode === 'fallback') {
      renderFallbackCanvasChart(assetData);
      return;
    }
    if (!chartCtx.tvChart || !chartCtx.candleSeries) return;

    // 1. Toggle EMA visibility
    const showEma = state.layers.ema;
    if (chartCtx.ema20Series) chartCtx.ema20Series.applyOptions({ visible: showEma });
    if (chartCtx.ema50Series) chartCtx.ema50Series.applyOptions({ visible: showEma });
    if (chartCtx.ema200Series) chartCtx.ema200Series.applyOptions({ visible: showEma });

    // 2. Rebuild price lines (S/R + Forecast)
    clearChartPriceLines();

    const LineStyle = window.LightweightCharts && window.LightweightCharts.LineStyle
      ? window.LightweightCharts.LineStyle
      : { Solid: 0, Dotted: 1, Dashed: 2, LargeDashed: 3 };

    const sr = assetData.support_resistance || {};
    if (state.layers.sr) {
      const resList = Array.isArray(sr.resistances) ? sr.resistances.slice(0, 4) : [];
      resList.forEach(function (lvl, idx) {
        const p = toNum(lvl && lvl.price);
        if (p === null) return;
        const st = normalizeStrength(lvl);
        const line = chartCtx.candleSeries.createPriceLine({
          price: p,
          color: idx === 0 ? '#F43F5E' : 'rgba(244, 63, 94, 0.72)',
          lineWidth: st.cls === 'strength-strong' ? 2 : 1,
          lineStyle: st.cls === 'strength-strong' ? LineStyle.Solid : LineStyle.Dashed,
          axisLabelVisible: true,
          title: lvl.label || 'R' + (idx + 1),
        });
        chartCtx.priceLines.push(line);
      });

      const supList = Array.isArray(sr.supports) ? sr.supports.slice(0, 4) : [];
      supList.forEach(function (lvl, idx) {
        const p = toNum(lvl && lvl.price);
        if (p === null) return;
        const st = normalizeStrength(lvl);
        const line = chartCtx.candleSeries.createPriceLine({
          price: p,
          color: idx === 0 ? '#10B981' : 'rgba(16, 185, 129, 0.72)',
          lineWidth: st.cls === 'strength-strong' ? 2 : 1,
          lineStyle: st.cls === 'strength-strong' ? LineStyle.Solid : LineStyle.Dashed,
          axisLabelVisible: true,
          title: lvl.label || 'S' + (idx + 1),
        });
        chartCtx.priceLines.push(line);
      });
    }

    const fc = assetData.forecast;
    if (state.layers.forecast && fc) {
      const pred = toNum(fc.predicted_close);
      const p10 = toNum(fc.range_low_p10);
      const p90 = toNum(fc.range_high_p90);

      if (pred !== null) {
        chartCtx.priceLines.push(
          chartCtx.candleSeries.createPriceLine({
            price: pred,
            color: '#38BDF8',
            lineWidth: 2,
            lineStyle: LineStyle.Dashed,
            axisLabelVisible: true,
            title: 'Forecast +1D',
          })
        );
      }
      if (p90 !== null) {
        chartCtx.priceLines.push(
          chartCtx.candleSeries.createPriceLine({
            price: p90,
            color: 'rgba(245, 158, 11, 0.85)',
            lineWidth: 1,
            lineStyle: LineStyle.Dotted,
            axisLabelVisible: true,
            title: 'P90 High',
          })
        );
      }
      if (p10 !== null) {
        chartCtx.priceLines.push(
          chartCtx.candleSeries.createPriceLine({
            price: p10,
            color: 'rgba(245, 158, 11, 0.85)',
            lineWidth: 1,
            lineStyle: LineStyle.Dotted,
            axisLabelVisible: true,
            title: 'P10 Low',
          })
        );
      }
    }
  }

  function renderChart(assetData) {
    const sym = (assetData && assetData.symbol) || state.activeAsset;
    const isBtc = sym === 'BTC';

    const badge = document.getElementById('chart-asset-badge');
    const title = document.getElementById('chart-title');
    const srcPill = document.getElementById('chart-source-pill');

    if (badge) {
      badge.textContent = sym;
      badge.className = 'asset-mini-badge ' + (isBtc ? 'badge-btc' : 'badge-gold');
    }
    if (title) {
      const pair = (assetData && assetData.ticker && assetData.ticker.pair) || (isBtc ? 'BTC / USD' : 'XAU / USD');
      title.textContent = pair + ' — กราฟแท่งเทียน (' + state.activeTimeframe.toUpperCase() + ')';
    }
    if (srcPill) {
      const src = (assetData && assetData.data_source) || (assetData && assetData.ticker && assetData.ticker.source) || 'Feed';
      srcPill.textContent = assetData && assetData.is_fallback ? src + ' · Fallback' : src;
    }

    const candles = normalizeCandles(assetData && assetData.candles);
    chartCtx.lastCandles = candles;
    updateOhlcReadout(candles[candles.length - 1] || null, sym);

    const hasTv = ensureTvChart();
    if (!hasTv) {
      renderFallbackCanvasChart(assetData);
      return;
    }

    chartCtx.tvChart.timeScale().applyOptions({
      timeVisible: state.activeTimeframe !== '1d',
      secondsVisible: false,
    });

    chartCtx.candleSeries.setData(
      candles.map(function (c) {
        return { time: c.time, open: c.open, high: c.high, low: c.low, close: c.close };
      })
    );

    chartCtx.volumeSeries.setData(
      candles.map(function (c) {
        return {
          time: c.time,
          value: c.volume,
          color: c.close >= c.open ? 'rgba(16, 185, 129, 0.28)' : 'rgba(244, 63, 94, 0.28)',
        };
      })
    );

    const emaRaw = (assetData && assetData.ema_series) || {};
    chartCtx.ema20Series.setData(normalizeEmaPoints(emaRaw.ema20, candles));
    chartCtx.ema50Series.setData(normalizeEmaPoints(emaRaw.ema50, candles));
    chartCtx.ema200Series.setData(normalizeEmaPoints(emaRaw.ema200, candles));

    applyChartLayers(assetData);
    chartCtx.tvChart.timeScale().fitContent();
  }

  // Offline / Fallback HTML5 Canvas Candlestick Renderer
  function renderFallbackCanvasChart(assetData) {
    const canvas = document.getElementById('fallback-chart-canvas');
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(300, Math.floor(rect.width || 780));
    const height = Math.max(260, Math.floor(rect.height || 460));
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Background
    ctx.fillStyle = '#0A101B';
    ctx.fillRect(0, 0, width, height);

    const candles = normalizeCandles(assetData && assetData.candles);
    if (candles.length === 0) {
      ctx.fillStyle = '#94A3B8';
      ctx.font = '13px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('ไม่พบข้อมูลแท่งเทียนสำหรับแสดงผล', width / 2, height / 2);
      return;
    }

    const visible = candles.slice(-90);
    const padLeft = 16;
    const padRight = 84;
    const padTop = 18;
    const padBottom = 34;
    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;
    const priceH = plotH * 0.78;
    const volTop = padTop + priceH + 8;
    const volH = plotH * 0.20;

    let minP = Infinity;
    let maxP = -Infinity;
    let maxV = 1;
    for (let i = 0; i < visible.length; i++) {
      if (visible[i].low < minP) minP = visible[i].low;
      if (visible[i].high > maxP) maxP = visible[i].high;
      if (visible[i].volume > maxV) maxV = visible[i].volume;
    }

    const span = maxP - minP || 1;
    minP -= span * 0.06;
    maxP += span * 0.06;

    function yOf(price) {
      return padTop + ((maxP - price) / (maxP - minP)) * priceH;
    }

    // Horizontal grid & right price axis
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
    ctx.lineWidth = 1;
    ctx.fillStyle = '#64748B';
    ctx.font = '11px JetBrains Mono, monospace';
    ctx.textAlign = 'left';

    const gridSteps = 5;
    for (let g = 0; g <= gridSteps; g++) {
      const y = padTop + (priceH / gridSteps) * g;
      const pVal = maxP - ((maxP - minP) / gridSteps) * g;
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(width - padRight, y);
      ctx.stroke();
      ctx.fillText(formatPrice(pVal, assetData.symbol), width - padRight + 6, y + 4);
    }

    // Candles & Volume
    const stepX = plotW / visible.length;
    const bodyW = Math.max(2, Math.min(10, stepX * 0.65));

    for (let i = 0; i < visible.length; i++) {
      const c = visible[i];
      const cx = padLeft + i * stepX + stepX / 2;
      const isUp = c.close >= c.open;
      const col = isUp ? '#10B981' : '#F43F5E';

      // Volume bar
      const vh = (c.volume / maxV) * volH;
      ctx.fillStyle = isUp ? 'rgba(16, 185, 129, 0.28)' : 'rgba(244, 63, 94, 0.28)';
      ctx.fillRect(cx - bodyW / 2, volTop + volH - vh, bodyW, vh);

      // Wick
      ctx.strokeStyle = col;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx, yOf(c.high));
      ctx.lineTo(cx, yOf(c.low));
      ctx.stroke();

      // Body
      const yO = yOf(c.open);
      const yC = yOf(c.close);
      const topY = Math.min(yO, yC);
      const bh = Math.max(1.5, Math.abs(yC - yO));
      ctx.fillStyle = col;
      ctx.fillRect(cx - bodyW / 2, topY, bodyW, bh);
    }

    // EMA Overlay lines
    if (state.layers.ema && assetData.ema_series) {
      const timeIndex = new Map();
      visible.forEach(function (c, idx) {
        timeIndex.set(c.time, idx);
      });
      const emaConfigs = [
        { data: normalizeEmaPoints(assetData.ema_series.ema20, candles), color: '#38BDF8' },
        { data: normalizeEmaPoints(assetData.ema_series.ema50, candles), color: '#A78BFA' },
        { data: normalizeEmaPoints(assetData.ema_series.ema200, candles), color: '#F59E0B' },
      ];
      emaConfigs.forEach(function (cfg) {
        ctx.strokeStyle = cfg.color;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        let started = false;
        for (let i = 0; i < cfg.data.length; i++) {
          const idx = timeIndex.get(cfg.data[i].time);
          if (idx === undefined) continue;
          const x = padLeft + idx * stepX + stepX / 2;
          const y = yOf(cfg.data[i].value);
          if (!started) {
            ctx.moveTo(x, y);
            started = true;
          } else {
            ctx.lineTo(x, y);
          }
        }
        ctx.stroke();
      });
    }

    // Horizontal lines helper
    function drawHLine(price, color, label, dash) {
      if (!isFiniteNum(price) || price < minP || price > maxP) return;
      const y = yOf(price);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.2;
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(width - padRight, y);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = color;
      ctx.font = '10px JetBrains Mono, monospace';
      ctx.fillText(label, padLeft + 4, y - 3);
      ctx.restore();
    }

    if (state.layers.sr && assetData.support_resistance) {
      const sr = assetData.support_resistance;
      (sr.resistances || []).slice(0, 4).forEach(function (r, i) {
        drawHLine(toNum(r.price), '#F43F5E', r.label || 'R' + (i + 1), [5, 4]);
      });
      (sr.supports || []).slice(0, 4).forEach(function (s, i) {
        drawHLine(toNum(s.price), '#10B981', s.label || 'S' + (i + 1), [5, 4]);
      });
    }

    if (state.layers.forecast && assetData.forecast) {
      drawHLine(toNum(assetData.forecast.predicted_close), '#38BDF8', 'Forecast +1D', [6, 4]);
      drawHLine(toNum(assetData.forecast.range_high_p90), '#F59E0B', 'P90', [2, 3]);
      drawHLine(toNum(assetData.forecast.range_low_p10), '#F59E0B', 'P10', [2, 3]);
    }
  }

  // =========================================================================
  // Key Support & Resistance Matrix Renderer
  // =========================================================================

  function renderSupportResistance(assetData) {
    const sym = (assetData && assetData.symbol) || state.activeAsset;
    const currentPrice = toNum(assetData && assetData.ticker && assetData.ticker.price);
    const sr = (assetData && assetData.support_resistance) || {};
    const pivots = sr.pivots || {};
    const emas = sr.emas || {};

    // Pivot & EMA top strip
    const strip = document.getElementById('pivot-ema-strip');
    if (strip) {
      clearNode(strip);
      const items = [
        { key: 'Pivot (PP)', val: toNum(pivots.pp), isPrice: true },
        { key: 'ATR (14)', val: toNum(sr.atr14), isPrice: false },
        { key: 'EMA 20', val: toNum(emas.ema20), isPrice: true },
        { key: 'EMA 50', val: toNum(emas.ema50), isPrice: true },
        { key: 'EMA 200', val: toNum(emas.ema200), isPrice: true },
      ];

      items.forEach(function (it) {
        let diffNode = null;
        if (it.isPrice && it.val !== null && it.val > 0 && currentPrice !== null && currentPrice > 0) {
          const pct = ((currentPrice - it.val) / it.val) * 100;
          const above = pct >= 0;
          diffNode = el('span', {
            className: 'pivot-diff mono-num ' + (above ? 'text-bull' : 'text-bear'),
            text: (above ? 'เหนือ ' : 'ต่ำกว่า ') + Math.abs(pct).toFixed(2) + '%',
          });
        } else if (!it.isPrice && it.val !== null && currentPrice !== null && currentPrice > 0) {
          const atrPct = (it.val / currentPrice) * 100;
          diffNode = el('span', {
            className: 'pivot-diff mono-num text-amber',
            text: atrPct.toFixed(2) + '% ของราคา',
          });
        }

        strip.appendChild(
          el('div', { className: 'pivot-pill' }, [
            el('span', { className: 'pivot-key', text: it.key }),
            el('strong', { className: 'pivot-val mono-num', text: it.val !== null ? formatPrice(it.val, sym) : '--' }),
            diffNode,
          ])
        );
      });
    }

    // Classic Daily Pivot Sub-Row (S3..R3)
    const classicBar = document.getElementById('classic-pivots-bar');
    if (classicBar) {
      clearNode(classicBar);
      const pKeys = [
        { k: 's3', lbl: 'S3', cls: 'text-bull' },
        { k: 's2', lbl: 'S2', cls: 'text-bull' },
        { k: 's1', lbl: 'S1', cls: 'text-bull' },
        { k: 'pp', lbl: 'PP', cls: 'text-cyan' },
        { k: 'r1', lbl: 'R1', cls: 'text-bear' },
        { k: 'r2', lbl: 'R2', cls: 'text-bear' },
        { k: 'r3', lbl: 'R3', cls: 'text-bear' },
      ];
      classicBar.appendChild(el('span', { className: 'meta-label', text: 'Classic Pivots:' }));
      pKeys.forEach(function (pk) {
        const val = toNum(pivots[pk.k]);
        classicBar.appendChild(
          el('span', { className: 'classic-pivot-chip' }, [
            el('strong', { className: pk.cls, text: pk.lbl }),
            el('span', { text: val !== null ? formatPrice(val, sym) : '--' }),
          ])
        );
      });
    }

    // Render Resistance & Support lists
    renderSrList('sr-resistance-list', sr.resistances, 'res', sym);
    renderSrList('sr-support-list', sr.supports, 'sup', sym);
  }

  function renderSrList(containerId, levels, side, sym) {
    const box = document.getElementById(containerId);
    if (!box) return;
    clearNode(box);

    if (!Array.isArray(levels) || levels.length === 0) {
      box.appendChild(
        el('div', {
          className: 'empty-state',
          text: side === 'res' ? 'ไม่พบแนวต้านสำคัญในช่วงราคานี้' : 'ไม่พบแนวรับสำคัญในช่วงราคานี้',
        })
      );
      return;
    }

    const isRes = side === 'res';
    levels.slice(0, 4).forEach(function (lvl, idx) {
      const label = (lvl && lvl.label) || (isRes ? 'R' + (idx + 1) : 'S' + (idx + 1));
      const price = toNum(lvl && lvl.price);
      const dist = toNum(lvl && lvl.distance_pct);
      const touches = toNum(lvl && lvl.touches, 0);
      const st = normalizeStrength(lvl);
      const methods = Array.isArray(lvl && lvl.methods) ? lvl.methods : [];

      const methodChips = methods.map(function (m) {
        return el('span', { className: 'method-chip', text: String(m) });
      });

      const row = el('div', { className: 'sr-row' }, [
        el('div', { className: 'sr-row-top' }, [
          el('div', { className: 'sr-label-price' }, [
            el('span', { className: 'sr-tag ' + (isRes ? 'sr-tag-res' : 'sr-tag-sup'), text: label }),
            el('span', { className: 'sr-price mono-num', text: formatPrice(price, sym) }),
          ]),
          el('span', {
            className: 'sr-dist mono-num ' + (isRes ? 'text-bear' : 'text-bull'),
            text: formatPct(dist, true),
          }),
        ]),
        el('div', { className: 'sr-row-mid' }, [
          el('span', { className: 'strength-pill ' + st.cls, text: st.label }),
          el('div', { className: 'strength-bar-track', title: 'ความแข็งแกร่ง ' + st.pct + '%' }, [
            el('div', {
              className: 'strength-bar-fill ' + (isRes ? 'fill-res' : 'fill-sup'),
              style: { width: st.pct + '%' },
            }),
          ]),
          el('span', { className: 'sr-touches mono-num', text: touches + ' สัมผัส' }),
        ]),
        methodChips.length > 0 ? el('div', { className: 'sr-methods' }, methodChips) : null,
      ]);

      box.appendChild(row);
    });
  }

  // =========================================================================
  // 1-Day ML Forecast & Backtest Renderer
  // =========================================================================

  function renderForecast(assetData) {
    const sym = (assetData && assetData.symbol) || state.activeAsset;
    const fc = assetData && assetData.forecast;
    const container = document.getElementById('forecast-content');
    const dirBadge = document.getElementById('forecast-direction-badge');
    const genSub = document.getElementById('forecast-generated-at');

    if (!container) return;
    clearNode(container);

    if (!fc) {
      if (dirBadge) {
        dirBadge.textContent = '--';
        dirBadge.className = 'dir-badge dir-neutral';
      }
      container.appendChild(el('div', { className: 'empty-state', text: 'ไม่มีข้อมูลพยากรณ์สำหรับสินทรัพย์นี้' }));
      return;
    }

    const dir = normalizeDirection(fc.direction);
    if (dirBadge) {
      dirBadge.textContent = dir.arrow + ' ' + dir.label;
      dirBadge.className = 'dir-badge ' + dir.cls;
    }
    if (genSub) {
      genSub.textContent =
        'Horizon: ' + (fc.horizon || '1D') + (fc.generated_at ? ' · คำนวณเมื่อ ' + formatTimeHMS(fc.generated_at) : '');
    }

    const curPrice = toNum(fc.current_price, toNum(assetData.ticker && assetData.ticker.price));
    const predPrice = toNum(fc.predicted_close);
    const predRet = toNum(fc.predicted_return_pct);
    const p10 = toNum(fc.range_low_p10);
    const p90 = toNum(fc.range_high_p90);
    const conf = normalizeConfidence(fc.confidence_score);
    const regime = fc.regime || {};

    // Regime styling
    const regState = String(regime.state || '').toLowerCase();
    let regCls = '';
    if (regState.includes('bull') || regState.includes('up')) regCls = 'regime-bull';
    else if (regState.includes('bear') || regState.includes('down')) regCls = 'regime-bear';
    else if (regState.includes('vol') || regState.includes('side') || regState.includes('chop')) regCls = 'regime-volatile';

    const retCls = predRet !== null && predRet > 0 ? 'change-up' : predRet !== null && predRet < 0 ? 'change-down' : 'change-flat';

    // 1. Hero Block
    const hero = el('div', { className: 'fc-hero' }, [
      el('div', { className: 'fc-hero-top' }, [
        el('div', null, [
          el('div', { className: 'fc-hero-label', text: 'ราคาปิดคาดการณ์พรุ่งนี้ (+1D Target P50)' }),
          el('div', { className: 'fc-hero-price mono-num', text: formatPrice(predPrice, sym) }),
          el('span', {
            className: 'fc-return-pill mono-num ' + retCls,
            text: 'คาดเปลี่ยนแปลง ' + formatPct(predRet, true),
          }),
        ]),
        el('div', { className: 'fc-confidence-box' }, [
          el('span', { className: 'fc-hero-label', text: 'ความเชื่อมั่นโมเดล' }),
          el('span', { className: 'fc-conf-val mono-num', text: conf !== null ? conf.toFixed(1) + '%' : '--' }),
        ]),
      ]),
      el('div', { className: 'fc-regime-row' }, [
        el('span', {
          className: 'regime-pill ' + regCls,
          text: 'HMM: ' + (regime.label_th || regime.state || 'ไม่ระบุสภาวะตลาด'),
        }),
        el('span', {
          className: 'regime-vol mono-num',
          text: 'ความผันผวน ' + (toNum(regime.volatility_pct) !== null ? toNum(regime.volatility_pct).toFixed(2) + '%' : '--'),
        }),
      ]),
    ]);

    // 2. Visual Range Bar (P10 — Current — Target P50 — P90)
    const vals = [p10, p90, curPrice, predPrice].filter(isFiniteNum);
    let minV = vals.length ? Math.min.apply(null, vals) : 0;
    let maxV = vals.length ? Math.max.apply(null, vals) : 1;
    const padSpan = (maxV - minV) * 0.05 || 1;
    minV -= padSpan;
    maxV += padSpan;

    function posPct(v) {
      if (!isFiniteNum(v) || maxV === minV) return 50;
      const pct = ((v - minV) / (maxV - minV)) * 100;
      return Math.max(3, Math.min(97, pct));
    }

    const curLeft = posPct(curPrice);
    const tgtLeft = posPct(predPrice);

    const rangeSection = el('div', null, [
      el('div', { className: 'fc-section-title' }, [
        el('span', { text: 'กรอบความน่าจะเป็น 80% (P10 – P90 Range)' }),
      ]),
      el('div', { className: 'range-box' }, [
        el('div', { className: 'range-endpoints mono-num' }, [
          el('div', { className: 'range-end' }, [
            el('span', { className: 'range-end-label', text: 'Low (P10)' }),
            el('span', { className: 'range-end-val text-bear', text: formatPrice(p10, sym) }),
          ]),
          el('div', { className: 'range-end range-end-right' }, [
            el('span', { className: 'range-end-label', text: 'High (P90)' }),
            el('span', { className: 'range-end-val text-bull', text: formatPrice(p90, sym) }),
          ]),
        ]),
        el('div', { className: 'range-track-wrap' }, [
          el('div', { className: 'range-track' }, [
            el(
              'div',
              {
                className: 'range-marker',
                style: { left: curLeft + '%' },
                title: 'ราคาปัจจุบัน: ' + formatPrice(curPrice, sym),
              },
              [el('div', { className: 'marker-current-tick' })]
            ),
            el(
              'div',
              {
                className: 'range-marker',
                style: { left: tgtLeft + '%' },
                title: 'เป้าหมาย P50: ' + formatPrice(predPrice, sym),
              },
              [el('div', { className: 'marker-target-dot' })]
            ),
          ]),
        ]),
        el('div', { className: 'range-legend-row mono-num' }, [
          el('span', { className: 'range-legend-item' }, [
            el('span', { className: 'dot-cur' }),
            'ปัจจุบัน: ' + formatPrice(curPrice, sym),
          ]),
          el('span', { className: 'range-legend-item' }, [
            el('span', { className: 'dot-tgt' }),
            'เป้า P50: ' + formatPrice(predPrice, sym),
          ]),
        ]),
      ]),
    ]);

    // 3. Model Breakdown (LightGBM Quantile vs Ridge Regression)
    const mb = fc.model_breakdown || {};
    const weights = mb.ensemble_weights || {};
    const lgbmW = toNum(weights.lgbm !== undefined ? weights.lgbm : weights.lightgbm !== undefined ? weights.lightgbm : weights.lgbm_p50);
    const ridgeW = toNum(weights.ridge !== undefined ? weights.ridge : weights.ridge_regression);

    function fmtWeight(w) {
      if (w === null) return '';
      const pct = w <= 1 ? Math.round(w * 100) : Math.round(w);
      return pct + '%';
    }

    const lgbmP50 = toNum(mb.lgbm_p50_price);
    const ridgeP = toNum(mb.ridge_price);
    const lgbmDiffPct = lgbmP50 !== null && curPrice ? ((lgbmP50 - curPrice) / curPrice) * 100 : null;
    const ridgeDiffPct = ridgeP !== null && curPrice ? ((ridgeP - curPrice) / curPrice) * 100 : null;

    const modelSection = el('div', null, [
      el('div', { className: 'fc-section-title' }, [
        el('span', { text: 'รายละเอียดโมเดล (Model Breakdown)' }),
      ]),
      el('div', { className: 'model-grid' }, [
        el('div', { className: 'model-tile' }, [
          el('div', { className: 'model-tile-head' }, [
            el('span', { text: 'LightGBM P50' }),
            lgbmW !== null ? el('span', { className: 'weight-tag', text: 'W ' + fmtWeight(lgbmW) }) : null,
          ]),
          el('div', { className: 'model-price mono-num', text: formatPrice(lgbmP50, sym) }),
          el('div', {
            className: 'model-sub mono-num',
            text:
              (lgbmDiffPct !== null ? formatPct(lgbmDiffPct, true) + ' · ' : '') +
              'P10 ' +
              formatPrice(mb.lgbm_p10_price, sym),
          }),
        ]),
        el('div', { className: 'model-tile' }, [
          el('div', { className: 'model-tile-head' }, [
            el('span', { text: 'Ridge Regression' }),
            ridgeW !== null ? el('span', { className: 'weight-tag', text: 'W ' + fmtWeight(ridgeW) }) : null,
          ]),
          el('div', { className: 'model-price mono-num', text: formatPrice(ridgeP, sym) }),
          el('div', {
            className: 'model-sub mono-num',
            text:
              (ridgeDiffPct !== null ? formatPct(ridgeDiffPct, true) + ' · ' : '') +
              'P90 ' +
              formatPrice(mb.lgbm_p90_price, sym),
          }),
        ]),
      ]),
    ]);

    // 4. Walk-Forward Backtest (60 days)
    const bt = fc.backtest_metrics || {};
    const btDays = toNum(bt.window_days, 60);
    const dirAcc = toNum(bt.directional_accuracy_pct);
    const mae = toNum(bt.mae);
    const mape = toNum(bt.mape_pct);
    const cov = toNum(bt.band_coverage_pct);
    const recent = Array.isArray(bt.recent_predictions) ? bt.recent_predictions.slice(-14) : [];

    const recentHits = recent.filter(function (r) {
      return Boolean(r && r.hit_direction);
    }).length;

    const hitDots = recent.map(function (r) {
      const ok = Boolean(r && r.hit_direction);
      const tip =
        (r.date || '') +
        ' | จริง: ' +
        formatPrice(r.actual, sym) +
        ' | คาด: ' +
        formatPrice(r.predicted, sym) +
        (ok ? ' (ถูกทิศทาง)' : ' (ผิดทิศทาง)');
      return el('span', {
        className: 'hit-dot ' + (ok ? 'hit-dot-ok' : 'hit-dot-miss'),
        title: tip,
        text: ok ? '✓' : '✕',
      });
    });

    const tableRows = recent
      .slice()
      .reverse()
      .slice(0, 10)
      .map(function (r) {
        const ok = Boolean(r && r.hit_direction);
        return el('tr', null, [
          el('td', {
            className: 'mono-num',
            text: r && r.date && String(r.date).length >= 10 ? String(r.date).slice(5) : String((r && r.date) || '--'),
          }),
          el('td', { className: 'num mono-num', text: formatPrice(r.actual, sym) }),
          el('td', { className: 'num mono-num', text: formatPrice(r.predicted, sym) }),
          el('td', {
            className: 'num ' + (ok ? 'text-bull' : 'text-bear'),
            text: ok ? '✓ Hit' : '✕ Miss',
          }),
        ]);
      });

    const backtestSection = el('div', null, [
      el('div', { className: 'fc-section-title' }, [
        el('span', { text: 'Walk-Forward Backtest (' + btDays + ' วัน)' }),
      ]),
      el('div', { className: 'kpi-grid' }, [
        el('div', { className: 'kpi-tile' }, [
          el('span', { className: 'kpi-label', text: 'Directional Accuracy' }),
          el('strong', {
            className: 'kpi-val mono-num ' + (dirAcc !== null && dirAcc >= 55 ? 'text-bull' : ''),
            text: dirAcc !== null ? dirAcc.toFixed(1) + '%' : '--',
          }),
        ]),
        el('div', { className: 'kpi-tile' }, [
          el('span', { className: 'kpi-label', text: 'MAE (ค่าคลาดเคลื่อนเฉลี่ย)' }),
          el('strong', { className: 'kpi-val mono-num', text: formatPrice(mae, sym) }),
        ]),
        el('div', { className: 'kpi-tile' }, [
          el('span', { className: 'kpi-label', text: 'MAPE %' }),
          el('strong', { className: 'kpi-val mono-num', text: mape !== null ? mape.toFixed(2) + '%' : '--' }),
        ]),
        el('div', { className: 'kpi-tile' }, [
          el('span', { className: 'kpi-label', text: 'P10–P90 Coverage' }),
          el('strong', { className: 'kpi-val mono-num text-cyan', text: cov !== null ? cov.toFixed(1) + '%' : '--' }),
        ]),
      ]),
      recent.length > 0
        ? el('div', { className: 'recent-bt-box' }, [
            el('div', { className: 'recent-bt-head' }, [
              el('span', { text: 'ผลย้อนหลัง ' + recent.length + ' วันล่าสุด (Predicted vs Actual)' }),
              el('strong', { className: 'mono-num text-bull', text: recentHits + '/' + recent.length + ' Hit' }),
            ]),
            el('div', { className: 'hit-dots-strip' }, hitDots),
            el('div', { className: 'bt-mini-table-wrap' }, [
              el('table', { className: 'bt-mini-table' }, [
                el('thead', null, [
                  el('tr', null, [
                    el('th', { text: 'วันที่' }),
                    el('th', { className: 'num', text: 'ราคาจริง' }),
                    el('th', { className: 'num', text: 'คาดการณ์' }),
                    el('th', { className: 'num', text: 'ทิศทาง' }),
                  ]),
                ]),
                el('tbody', null, tableRows),
              ]),
            ]),
          ])
        : null,
    ]);

    // 5. Top 5 Feature Importances
    const features = Array.isArray(fc.top_features) ? fc.top_features.slice(0, 5) : [];
    const maxImp = features.reduce(function (m, f) {
      const v = toNum(f && f.importance_pct, 0);
      return v > m ? v : m;
    }, 1);

    const featureSection =
      features.length > 0
        ? el('div', null, [
            el('div', { className: 'fc-section-title' }, [
              el('span', { text: 'ปัจจัยที่มีผลสูงสุด (Top 5 Features)' }),
            ]),
            el(
              'div',
              { className: 'feature-list' },
              features.map(function (f) {
                const pct = toNum(f && f.importance_pct, 0);
                const relWidth = Math.max(6, Math.min(100, (pct / maxImp) * 100));
                const labelText =
                  f.label_th && f.name
                    ? f.label_th + ' (' + f.name + ')'
                    : f.label_th || f.name || 'Feature';
                return el('div', { className: 'feature-item' }, [
                  el('div', { className: 'feature-head' }, [
                    el('span', { className: 'feature-name', title: labelText, text: labelText }),
                    el('span', { className: 'feature-pct mono-num', text: pct.toFixed(1) + '%' }),
                  ]),
                  el('div', { className: 'feature-bar-track' }, [
                    el('div', { className: 'feature-bar-fill', style: { width: relWidth + '%' } }),
                  ]),
                ]);
              })
            ),
          ])
        : null;

    // 6. Disclaimer Footer
    const disclaimerText =
      fc.disclaimer ||
      'หมายเหตุ: ค่าพยากรณ์สร้างจากแบบจำลองทางสถิติและ Machine Learning บนข้อมูลย้อนหลัง เพื่อการศึกษาและวิเคราะห์ความเสี่ยงเท่านั้น ไม่ใช่คำแนะนำการลงทุน';
    const disclaimerBox = el('div', { className: 'disclaimer-box', text: disclaimerText });

    container.appendChild(hero);
    container.appendChild(rangeSection);
    container.appendChild(modelSection);
    container.appendChild(backtestSection);
    if (featureSection) container.appendChild(featureSection);
    container.appendChild(disclaimerBox);
  }

  // =========================================================================
  // Buy / Sell Pressure Meter Renderer (News Tab Top Strip)
  // =========================================================================

  function renderBuySellPressure(data) {
    if (!data) return;
    const pressureMap = data.market_pressure || {};
    const summaryMap = data.sentiment_summary || {};

    ['BTC', 'XAUUSD'].forEach(function (sym) {
      const container = document.getElementById('pressure-body-' + sym);
      if (!container) return;
      const item = pressureMap[sym];
      if (!item) return;

      clearNode(container);
      const isBtc = sym === 'BTC';
      const buyPct = Math.max(0, Math.min(100, toNum(item.buy_pct, 50)));
      const sellPct = Math.max(0, Math.min(100, toNum(item.sell_pct, 100 - buyPct)));
      const netScore = toNum(item.net_score, 0);
      const chgPct = toNum(item.change_24h_pct, 0);
      const comp = item.components || {};

      let statusCls = 'dir-neutral';
      if (buyPct >= 55) statusCls = 'dir-bull';
      else if (buyPct <= 45) statusCls = 'dir-bear';

      // Compare Market Pressure vs News Sentiment for Alignment / Divergence signal
      const sentBucket = summaryMap[sym] || summaryMap.ALL || null;
      const sentScore = normalizeSentimentScore(sentBucket);
      let alignText = '• รอดูทิศทางร่วมกับข่าว';
      let alignCls = 'align-badge';
      if ((buyPct >= 55 && sentScore >= 15) || (buyPct <= 45 && sentScore <= -15)) {
        alignText = '✓ สอดคล้องกับข่าว (Aligned)';
        alignCls = 'align-badge is-aligned';
      } else if ((buyPct >= 55 && sentScore <= -15) || (buyPct <= 45 && sentScore >= 15)) {
        alignText = '⚡ ขัดแย้งกับข่าว (Divergence)';
        alignCls = 'align-badge is-divergence';
      }

      const head = el('div', { className: 'pressure-head' }, [
        el('div', { className: 'pressure-id' }, [
          el('div', {
            className: 'ov-icon ' + (isBtc ? 'ov-icon-btc' : 'ov-icon-gold'),
            text: isBtc ? '₿' : 'Au',
          }),
          el('div', { className: 'pressure-title-wrap' }, [
            el('div', { className: 'pressure-title' }, [
              el('span', { text: 'แรงซื้อ–แรงขาย ' + (item.pair || sym) }),
              el('span', {
                className: 'pressure-price-inline mono-num',
                text: formatPrice(item.price, sym) + ' (' + formatPct(chgPct, true) + ')',
              }),
            ]),
            el('span', { className: 'pressure-mode-pill', text: 'แหล่งคำนวณ: ' + (item.mode || '1H Candle Flow') }),
          ]),
        ]),
        el('div', { className: 'pressure-badges' }, [
          el('span', { className: 'dir-badge ' + statusCls, text: item.status_th || item.status || 'สมดุล' }),
          el('span', { className: alignCls, text: alignText }),
        ]),
      ]);

      const labelsRow = el('div', { className: 'pressure-labels-row mono-num' }, [
        el('span', { className: 'pressure-side-buy', text: 'แรงซื้อ (Buy) ' + buyPct.toFixed(1) + '%' }),
        el('span', {
          className: 'pressure-side-net',
          text: 'สุทธิ ' + (netScore > 0 ? '+' : '') + netScore.toFixed(1),
        }),
        el('span', { className: 'pressure-side-sell', text: 'แรงขาย (Sell) ' + sellPct.toFixed(1) + '%' }),
      ]);

      const barTrack = el('div', { className: 'pressure-bar-track', role: 'img', 'aria-label': 'แรงซื้อ ' + buyPct.toFixed(1) + '% เทียบแรงขาย ' + sellPct.toFixed(1) + '%' }, [
        el('div', { className: 'pressure-bar-buy', style: { width: buyPct + '%' } }),
        el('div', { className: 'pressure-bar-sell', style: { width: sellPct + '%' } }),
        el('div', { className: 'pressure-bar-midline' }),
      ]);

      const chips = [
        el('span', { className: 'pm-chip mono-num' }, [
          'Candle Flow: ',
          el('strong', { text: toNum(comp.candle_pressure_pct, 50).toFixed(1) + '%' }),
        ]),
        el('span', { className: 'pm-chip mono-num' }, [
          'Vol ซื้อ 24H: ',
          el('strong', { text: toNum(comp.volume_buy_pct, 50).toFixed(1) + '%' }),
        ]),
        el('span', { className: 'pm-chip mono-num' }, [
          'RSI (1H): ',
          el('strong', { text: toNum(comp.rsi_1h, 50).toFixed(1) }),
        ]),
      ];

      if (isFiniteNum(comp.taker_buy_pct)) {
        chips.push(
          el('span', { className: 'pm-chip mono-num' }, [
            'Taker Buy: ',
            el('strong', { text: comp.taker_buy_pct.toFixed(1) + '%' }),
          ])
        );
      }
      if (isFiniteNum(comp.orderbook_bid_pct)) {
        chips.push(
          el('span', { className: 'pm-chip mono-num' }, [
            'Order Book Bid: ',
            el('strong', { text: comp.orderbook_bid_pct.toFixed(1) + '%' }),
          ])
        );
      }

      container.appendChild(head);
      container.appendChild(labelsRow);
      container.appendChild(barTrack);
      container.appendChild(el('div', { className: 'pressure-metrics-row' }, chips));
    });
  }

  // =========================================================================
  // ForexFactory Economic Calendar & Market-Tab Teaser Renderers
  // =========================================================================

  function renderForexFactoryCalendar(data) {
    if (!data) return;
    const allEvents = Array.isArray(data.economic_calendar) ? data.economic_calendar : [];
    const highCount =
      typeof data.high_impact_count === 'number'
        ? data.high_impact_count
        : allEvents.filter(function (ev) {
            return ev && ev.impact === 'High';
          }).length;

    const highPill = document.getElementById('ff-high-count-pill');
    const navHighBadge = document.getElementById('nav-high-impact-badge');
    const ffFallbackBadge = document.getElementById('ff-fallback-badge');

    if (highPill) highPill.textContent = highCount + ' กล่องแดง';
    if (navHighBadge) {
      navHighBadge.textContent = highCount + ' กล่องแดง';
      navHighBadge.classList.toggle('is-hidden', highCount <= 0);
    }
    if (ffFallbackBadge) {
      ffFallbackBadge.classList.toggle('is-hidden', !data.calendar_is_fallback);
    }

    const listEl = document.getElementById('ff-calendar-list');
    if (!listEl) return;
    clearNode(listEl);

    const f = state.ffFilter || 'ALL';
    const filtered = allEvents.filter(function (ev) {
      if (!ev) return false;
      if (f === 'TODAY') return Boolean(ev.is_today);
      if (f === 'HIGH') return String(ev.impact || '').toUpperCase() === 'HIGH';
      if (f === 'MEDIUM') return String(ev.impact || '').toUpperCase() === 'MEDIUM';
      if (f === 'USD') return String(ev.country || '').toUpperCase() === 'USD';
      return true;
    });

    if (filtered.length === 0) {
      listEl.appendChild(
        el('div', {
          className: 'empty-state',
          text:
            f === 'TODAY'
              ? 'วันนี้ไม่มีเหตุการณ์เศรษฐกิจระดับ High/Medium จาก ForexFactory (ลองกดดู "ทั้งหมด" สำหรับทั้งสัปดาห์)'
              : 'ไม่พบเหตุการณ์เศรษฐกิจจาก ForexFactory ที่ตรงกับตัวกรองในสัปดาห์นี้',
        })
      );
      return;
    }

    filtered.forEach(function (ev) {
      const impUp = String(ev.impact || '').toUpperCase();
      const cardCls =
        impUp === 'HIGH'
          ? 'ff-event-card impact-high'
          : impUp === 'MEDIUM'
            ? 'ff-event-card impact-medium'
            : 'ff-event-card';
      const impBadgeCls =
        impUp === 'HIGH'
          ? 'ff-impact-badge ff-impact-high'
          : impUp === 'MEDIUM'
            ? 'ff-impact-badge ff-impact-medium'
            : 'ff-impact-badge ff-impact-low';
      const impIcon = impUp === 'HIGH' ? '● ' : impUp === 'MEDIUM' ? '◐ ' : '○ ';
      const evalDir = normalizeDirection(ev.evaluation_sentiment || 'Neutral');

      const badgeChildren = [
        el('span', { className: impBadgeCls, text: impIcon + (ev.impact_th || ev.impact || 'Impact') }),
        el('span', { className: 'ff-ccy-pill', text: String(ev.country || 'USD') }),
      ];

      if (ev.is_today) {
        badgeChildren.push(el('span', { className: 'ff-today-pill', text: 'วันนี้' }));
      }

      const affected = Array.isArray(ev.affected_assets) ? ev.affected_assets : [];
      affected.forEach(function (sym) {
        const up = String(sym || '').toUpperCase();
        const cls = up === 'BTC' ? 'tag-asset-btc' : up === 'XAUUSD' ? 'tag-asset-gold' : 'tag-asset-macro';
        badgeChildren.push(el('span', { className: 'news-tag ' + cls, text: up }));
      });

      const cardNodes = [
        el('div', { className: 'ff-event-top' }, [
          el('div', { className: 'ff-event-badges' }, badgeChildren),
          el('span', { className: 'ff-event-time mono-num', text: ev.time_th || ev.event_at || '--' }),
        ]),
        el('div', { className: 'ff-eval-row' }, [
          el('h3', { className: 'ff-event-title', text: ev.title || ev.title_en || '(ไม่ระบุเหตุการณ์)' }),
          el('span', {
            className: 'dir-badge ' + evalDir.cls,
            title: 'ผลประเมินตัวเลขต่อ XAUUSD & BTC',
            text: evalDir.arrow + ' ' + evalDir.label,
          }),
        ]),
      ];

      if (ev.title_en && ev.title_en !== ev.title) {
        cardNodes.push(el('div', { className: 'ff-event-title-en', text: ev.title_en }));
      }

      if (ev.actual || ev.forecast || ev.previous) {
        const actualCls =
          ev.evaluation_sentiment === 'Bullish'
            ? 'ff-actual-bull'
            : ev.evaluation_sentiment === 'Bearish'
              ? 'ff-actual-bear'
              : '';
        const numItems = [];
        if (ev.actual) {
          numItems.push(
            el('span', { className: 'ff-num-item' }, [
              'จริง (Actual): ',
              el('strong', { className: actualCls, text: ev.actual }),
            ])
          );
        }
        numItems.push(
          el('span', { className: 'ff-num-item' }, [
            'คาดการณ์: ',
            el('strong', { text: ev.forecast || '—' }),
          ])
        );
        numItems.push(
          el('span', { className: 'ff-num-item' }, [
            'ครั้งก่อน: ',
            el('strong', { text: ev.previous || '—' }),
          ])
        );
        cardNodes.push(el('div', { className: 'ff-event-numbers mono-num' }, numItems));
      }

      const evalText = ev.evaluation_summary_th || ev.impact_note_th;
      if (evalText) {
        cardNodes.push(el('p', { className: 'ff-event-note', text: evalText }));
      }

      listEl.appendChild(el('article', { className: cardCls }, cardNodes));
    });
  }

  function renderTodayFfSummary(data) {
    const box = document.getElementById('today-ff-eval-box');
    if (!box) return;
    const tf = data && data.today_ff_summary;
    if (!tf) {
      box.classList.add('is-hidden');
      return;
    }
    box.classList.remove('is-hidden');
    clearNode(box);

    const dir = normalizeDirection(tf.label || 'Neutral');
    const scoreNum = toNum(tf.score, 0);

    box.appendChild(
      el('div', { className: 'today-ff-head' }, [
        el('div', { className: 'today-ff-title' }, [
          el('span', { text: 'ผลประเมินตัวเลขข่าว ForexFactory วันนี้' }),
          tf.date_th ? el('span', { className: 'ff-today-pill', text: tf.date_th }) : null,
        ]),
        el('div', { className: 'sentiment-score-wrap' }, [
          el('strong', {
            className: 'mono-num ' + dir.textCls,
            text: (scoreNum > 0 ? '+' : '') + Math.round(scoreNum),
          }),
          el('span', { className: 'dir-badge ' + dir.cls, text: dir.arrow + ' ' + dir.label }),
        ]),
      ])
    );

    if (tf.summary_th) {
      box.appendChild(el('p', { className: 'today-ff-summary', text: tf.summary_th }));
    }

    box.appendChild(
      el('div', { className: 'today-ff-meta mono-num' }, [
        el('div', { className: 'today-ff-counts' }, [
          el('span', { text: 'ทั้งหมดวันนี้: ' + (tf.total || 0) }),
          el('span', { text: 'ประกาศแล้ว: ' + (tf.released_count || 0) }),
          el('span', { text: 'รอประกาศ: ' + (tf.upcoming_count || 0) }),
          el('span', { className: 'text-bull', text: 'Bullish ' + (tf.bullish || 0) }),
          el('span', { className: 'text-bear', text: 'Bearish ' + (tf.bearish || 0) }),
        ]),
      ])
    );
  }

  function renderMarketNewsTeaser(data) {
    const container = document.getElementById('market-news-teaser');
    if (!container || !data) return;
    clearNode(container);

    const events = Array.isArray(data.economic_calendar) ? data.economic_calendar : [];
    const items = Array.isArray(data.items) ? data.items : [];
    const nextHigh =
      events.find(function (ev) {
        return ev && ev.impact === 'High';
      }) || events[0];

    if (nextHigh) {
      container.appendChild(
        el('div', { className: 'teaser-ff-box' }, [
          el('div', { className: 'teaser-ff-head' }, [
            el('span', { text: '● ForexFactory · ' + (nextHigh.impact_th || nextHigh.impact) }),
            el('span', { className: 'mono-num', text: nextHigh.time_th || '--' }),
          ]),
          el('div', { className: 'teaser-ff-title', text: nextHigh.title || nextHigh.title_en }),
          el('div', { className: 'teaser-ff-meta mono-num' }, [
            el('span', { text: 'สกุลเงิน: ' + (nextHigh.country || 'USD') }),
            el('span', { text: 'คาดการณ์: ' + (nextHigh.forecast || '—') }),
            el('span', { text: 'ครั้งก่อน: ' + (nextHigh.previous || '—') }),
          ]),
        ])
      );
    }

    const latestTwo = items.slice(0, 2);
    if (latestTwo.length > 0) {
      const list = el(
        'div',
        { className: 'teaser-headlines' },
        latestTwo.map(function (it) {
          const sDir = normalizeDirection(it && it.sentiment);
          return el('div', { className: 'teaser-headline-item' }, [
            el('span', { className: 'dir-badge ' + sDir.cls, text: sDir.arrow }),
            el('span', { text: (it && it.title) || '' }),
          ]);
        })
      );
      container.appendChild(list);
    }
  }

  // =========================================================================
  // News & Sentiment Hub Renderer
  // =========================================================================

  function renderNews(data) {
    if (!data) return;
    const items = Array.isArray(data.items) ? data.items : [];
    const summaryMap = data.sentiment_summary || {};
    const scope = state.newsAssetFilter || 'ALL';
    const bucket = summaryMap[scope] || summaryMap.ALL || null;

    const totalPill = document.getElementById('news-total-pill');
    const navNewsCount = document.getElementById('nav-news-count-badge');
    const fallbackBadge = document.getElementById('news-fallback-badge');
    const scopeLabel = document.getElementById('sentiment-scope-label');
    const scoreValEl = document.getElementById('sentiment-score-value');
    const labelPill = document.getElementById('sentiment-label-pill');
    const fillEl = document.getElementById('sentiment-bar-fill');
    const markerEl = document.getElementById('sentiment-bar-marker');
    const bullCountEl = document.getElementById('sc-bull-count');
    const neutCountEl = document.getElementById('sc-neut-count');
    const bearCountEl = document.getElementById('sc-bear-count');

    if (totalPill) totalPill.textContent = items.length + ' ข่าว';
    if (navNewsCount) {
      const allTotal = summaryMap.ALL && typeof summaryMap.ALL.total === 'number' ? summaryMap.ALL.total : items.length;
      navNewsCount.textContent = String(allTotal);
    }
    if (fallbackBadge) fallbackBadge.classList.toggle('is-hidden', !data.is_fallback);
    if (scopeLabel) scopeLabel.textContent = scope;

    // Also render Buy/Sell Pressure, ForexFactory economic calendar, Today summary & Market-Tab teaser
    renderBuySellPressure(data);
    renderForexFactoryCalendar(data);
    renderTodayFfSummary(data);
    renderMarketNewsTeaser(data);

    // Update Sentiment Meter (-100 to +100)
    const score = normalizeSentimentScore(bucket);
    const dir = normalizeDirection(bucket && bucket.label ? bucket.label : score > 10 ? 'Bullish' : score < -10 ? 'Bearish' : 'Neutral');
    const pctPos = Math.max(2, Math.min(98, (score + 100) / 2));

    if (scoreValEl) {
      scoreValEl.textContent = (score > 0 ? '+' : '') + score;
      scoreValEl.className = 'mono-num ' + dir.textCls;
    }
    if (labelPill) {
      labelPill.textContent = dir.label;
      labelPill.className = 'dir-badge ' + dir.cls;
    }
    if (markerEl) {
      markerEl.style.left = pctPos + '%';
    }
    if (fillEl) {
      if (score >= 0) {
        fillEl.style.left = '50%';
        fillEl.style.width = Math.min(50, score / 2) + '%';
        fillEl.style.background = '#10B981';
      } else {
        const w = Math.min(50, Math.abs(score) / 2);
        fillEl.style.left = 50 - w + '%';
        fillEl.style.width = w + '%';
        fillEl.style.background = '#F43F5E';
      }
    }

    if (bullCountEl) bullCountEl.textContent = String(bucket ? bucket.bullish || 0 : 0);
    if (neutCountEl) neutCountEl.textContent = String(bucket ? bucket.neutral || 0 : 0);
    if (bearCountEl) bearCountEl.textContent = String(bucket ? bucket.bearish || 0 : 0);

    // Render Feed Cards (100% XSS-safe via textContent & sanitizeUrl)
    const feed = document.getElementById('news-feed-list');
    if (!feed) return;
    clearNode(feed);

    if (items.length === 0) {
      feed.appendChild(el('div', { className: 'empty-state', text: 'ไม่พบข่าวสารที่ตรงกับเงื่อนไขการกรองในขณะนี้' }));
      return;
    }

    items.forEach(function (item) {
      const sDir = normalizeDirection(item && item.sentiment);
      const tagNodes = [
        el('span', { className: 'dir-badge ' + sDir.cls, text: sDir.arrow + ' ' + sDir.label }),
      ];

      const assetTags = Array.isArray(item && item.asset_tags) ? item.asset_tags : [];
      assetTags.forEach(function (tag) {
        const tUp = String(tag || '').toUpperCase();
        let tCls = 'tag-asset-macro';
        if (tUp.includes('BTC')) tCls = 'tag-asset-btc';
        else if (tUp.includes('XAU') || tUp.includes('GOLD')) tCls = 'tag-asset-gold';
        else if (tUp.includes('FOREXFACTORY')) tCls = 'tag-asset-ff';
        tagNodes.push(el('span', { className: 'news-tag ' + tCls, text: tUp === 'FOREXFACTORY' ? 'ForexFactory' : tUp }));
      });

      const impactTags = Array.isArray(item && item.impact_tags) ? item.impact_tags : [];
      impactTags.forEach(function (imp) {
        tagNodes.push(el('span', { className: 'news-tag tag-impact', text: String(imp) }));
      });

      const safeHref = sanitizeUrl(item && item.url);
      const headlineLink = el('a', {
        href: safeHref,
        target: '_blank',
        rel: 'noopener noreferrer',
        text: (item && item.title) || '(ไม่มีหัวข้อข่าว)',
      });

      const cardChildren = [
        el('div', { className: 'news-tags-row' }, tagNodes),
        el('h3', { className: 'news-headline' }, [headlineLink]),
      ];

      if (state.showOriginalEn && item && item.title_en && item.title_en !== item.title) {
        cardChildren.push(el('p', { className: 'news-title-en-ref', text: 'EN: ' + String(item.title_en) }));
      }

      if (item && item.ff_metrics && typeof item.ff_metrics === 'object') {
        const fm = item.ff_metrics;
        const actualCls =
          item.sentiment === 'Bullish'
            ? 'ff-actual-bull'
            : item.sentiment === 'Bearish'
              ? 'ff-actual-bear'
              : '';
        const metricNodes = [
          el('span', { className: 'ff-ccy-pill', text: String(fm.country || 'USD') }),
        ];
        if (fm.actual) {
          metricNodes.push(
            el('span', null, ['จริง: ', el('strong', { className: actualCls, text: String(fm.actual) })])
          );
        }
        if (fm.forecast) {
          metricNodes.push(el('span', null, ['คาดการณ์: ', el('strong', { text: String(fm.forecast) })]));
        }
        if (fm.previous) {
          metricNodes.push(el('span', null, ['ครั้งก่อน: ', el('strong', { text: String(fm.previous) })]));
        }
        if (fm.time_th) {
          metricNodes.push(el('span', null, [String(fm.time_th)]));
        }
        cardChildren.push(el('div', { className: 'news-ff-metrics-bar mono-num' }, metricNodes));
      }

      if (item && item.summary && String(item.summary).trim() !== '') {
        cardChildren.push(el('p', { className: 'news-summary', text: String(item.summary).trim() }));
      }

      cardChildren.push(
        el('div', { className: 'news-meta-footer' }, [
          el('span', { className: 'news-source', text: (item && item.source) || 'News Feed' }),
          el('span', {
            className: 'mono-num',
            text: formatRelativeThaiTime(item && item.published_at, item && item.published_ts),
          }),
        ])
      );

      const itemCls = item && item.ff_metrics ? 'news-item news-item-ff-today' : 'news-item';
      feed.appendChild(el('article', { className: itemCls }, cardChildren));
    });
  }

  // =========================================================================
  // Data Fetching Orchestration
  // =========================================================================

  function setChartLoading(loading) {
    const overlay = document.getElementById('chart-loading-overlay');
    if (overlay) overlay.classList.toggle('is-hidden', !loading);
  }

  async function loadOverview(force) {
    const seq = ++state.reqSeq.overview;
    const url = '/api/overview?force=' + (force ? 'true' : 'false');
    const data = await fetchJson(url);
    if (seq !== state.reqSeq.overview) return;
    state.overviewData = data;
    renderOverview(data);
    updateHeaderStatus();
  }

  async function loadActiveAsset(force) {
    const seq = ++state.reqSeq.asset;
    setChartLoading(true);
    const url =
      '/api/asset/' +
      encodeURIComponent(state.activeAsset) +
      '?timeframe=' +
      encodeURIComponent(state.activeTimeframe) +
      '&force=' +
      (force ? 'true' : 'false');
    try {
      const data = await fetchJson(url);
      if (seq !== state.reqSeq.asset) return;
      state.assetData = data;
      renderChart(data);
      renderSupportResistance(data);
      renderForecast(data);
      updateHeaderStatus();
    } finally {
      if (seq === state.reqSeq.asset) {
        setChartLoading(false);
      }
    }
  }

  async function loadNews(force) {
    const seq = ++state.reqSeq.news;
    const url =
      '/api/news?asset=' +
      encodeURIComponent(state.newsAssetFilter) +
      '&sentiment=' +
      encodeURIComponent(state.newsSentimentFilter) +
      '&force=' +
      (force ? 'true' : 'false');
    const data = await fetchJson(url);
    if (seq !== state.reqSeq.news) return;
    state.newsData = data;
    renderNews(data);
  }

  async function refreshAll(force) {
    if (state.isRefreshing && !force) return;
    state.isRefreshing = true;
    const refreshBtn = document.getElementById('btn-force-refresh');
    if (refreshBtn) refreshBtn.classList.add('is-spinning');

    try {
      const results = await Promise.allSettled([
        loadOverview(force),
        loadActiveAsset(force),
        loadNews(force),
      ]);

      const failures = results.filter(function (r) {
        return r.status === 'rejected';
      });
      if (failures.length > 0) {
        const msg = failures[0].reason && failures[0].reason.message ? failures[0].reason.message : 'ไม่สามารถโหลดข้อมูลบางส่วนได้';
        showErrorBanner('เกิดข้อผิดพลาดในการเชื่อมต่อ API: ' + msg);
      } else {
        hideErrorBanner();
      }
    } finally {
      state.isRefreshing = false;
      state.countdown = REFRESH_INTERVAL_SEC;
      updateCountdownDisplay();
      if (refreshBtn) refreshBtn.classList.remove('is-spinning');
    }
  }

  // =========================================================================
  // Auto-Refresh Countdown Timer
  // =========================================================================

  function updateCountdownDisplay() {
    const secEl = document.getElementById('countdown-seconds');
    const badge = document.getElementById('countdown-badge');
    if (secEl) secEl.textContent = state.countdown + 's';
    if (badge) badge.classList.toggle('is-paused', state.autoRefreshPaused);
  }

  function startAutoRefreshTimer() {
    setInterval(function () {
      if (state.autoRefreshPaused || state.isRefreshing) return;
      state.countdown -= 1;
      if (state.countdown <= 0) {
        state.countdown = REFRESH_INTERVAL_SEC;
        updateCountdownDisplay();
        refreshAll(false);
      } else {
        updateCountdownDisplay();
      }
    }, 1000);
  }

  // =========================================================================
  // Event Binding & Initialization
  // =========================================================================

  function switchPageTab(tab) {
    const target = tab === 'news' ? 'news' : 'market';
    state.activeTab = target;
    const marketPanel = document.getElementById('tab-panel-market');
    const newsPanel = document.getElementById('tab-panel-news');
    if (marketPanel) marketPanel.classList.toggle('is-hidden', target !== 'market');
    if (newsPanel) newsPanel.classList.toggle('is-hidden', target !== 'news');

    document.querySelectorAll('[data-page-tab]').forEach(function (btn) {
      const isAct = btn.getAttribute('data-page-tab') === target;
      btn.classList.toggle('is-active', isAct);
      btn.setAttribute('aria-selected', isAct ? 'true' : 'false');
    });

    if (target === 'market') {
      requestAnimationFrame(function () {
        const tvContainer = document.getElementById('tv-chart-container');
        if (chartCtx.mode === 'tv' && chartCtx.tvChart && tvContainer) {
          const rect = tvContainer.getBoundingClientRect();
          if (rect.width > 50 && rect.height > 50) {
            chartCtx.tvChart.applyOptions({
              width: Math.floor(rect.width),
              height: Math.floor(rect.height),
            });
            chartCtx.tvChart.timeScale().fitContent();
          }
        } else if (chartCtx.mode === 'fallback' && state.assetData) {
          renderFallbackCanvas(state.assetData);
        }
      });
    }
  }

  function switchAsset(symbol) {
    if (symbol !== 'BTC' && symbol !== 'XAUUSD') return;
    if (state.activeTab !== 'market') {
      switchPageTab('market');
    }
    if (state.activeAsset === symbol) return;
    state.activeAsset = symbol;
    syncActiveAssetUI();
    loadActiveAsset(false).catch(function (err) {
      showErrorBanner('โหลดข้อมูล ' + symbol + ' ไม่สำเร็จ: ' + (err.message || err));
    });
  }

  function bindEvents() {
    // Primary Page Tabs (Market Terminal vs Thai News & ForexFactory)
    document.querySelectorAll('[data-page-tab]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        switchPageTab(btn.getAttribute('data-page-tab'));
      });
    });

    const jumpNewsBtn = document.getElementById('btn-jump-news-tab');
    if (jumpNewsBtn) {
      jumpNewsBtn.addEventListener('click', function () {
        switchPageTab('news');
      });
    }

    // ForexFactory Calendar filters
    document.querySelectorAll('[data-ff-filter]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        const flt = btn.getAttribute('data-ff-filter') || 'ALL';
        state.ffFilter = flt;
        document.querySelectorAll('[data-ff-filter]').forEach(function (b) {
          b.classList.toggle('is-active', b.getAttribute('data-ff-filter') === flt);
        });
        if (state.newsData) {
          renderForexFactoryCalendar(state.newsData);
        }
      });
    });

    // Toggle original English reference headline
    const toggleEnBtn = document.getElementById('btn-toggle-en-title');
    if (toggleEnBtn) {
      toggleEnBtn.addEventListener('click', function () {
        state.showOriginalEn = !state.showOriginalEn;
        toggleEnBtn.setAttribute('aria-pressed', state.showOriginalEn ? 'true' : 'false');
        if (state.newsData) {
          renderNews(state.newsData);
        }
      });
    }
    // Header asset switcher pills
    document.querySelectorAll('[data-asset-switch]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        switchAsset(btn.getAttribute('data-asset-switch'));
      });
    });

    // Overview cards click & keyboard activation
    document.querySelectorAll('[data-asset-card]').forEach(function (card) {
      const sym = card.getAttribute('data-asset-card');
      card.addEventListener('click', function () {
        switchAsset(sym);
      });
      card.addEventListener('keydown', function (ev) {
        if (ev.key === 'Enter' || ev.key === ' ') {
          ev.preventDefault();
          switchAsset(sym);
        }
      });
    });

    // Timeframe buttons
    document.querySelectorAll('[data-tf]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        const tf = btn.getAttribute('data-tf');
        if (!tf || tf === state.activeTimeframe) return;
        state.activeTimeframe = tf;
        syncTimeframeUI();
        loadActiveAsset(false).catch(function (err) {
          showErrorBanner('โหลดไทม์เฟรม ' + tf.toUpperCase() + ' ไม่สำเร็จ: ' + (err.message || err));
        });
      });
    });

    // Chart layer toggle chips
    document.querySelectorAll('[data-layer]').forEach(function (chip) {
      chip.addEventListener('click', function () {
        const key = chip.getAttribute('data-layer');
        if (!key || !(key in state.layers)) return;
        state.layers[key] = !state.layers[key];
        chip.classList.toggle('is-active', state.layers[key]);
        chip.setAttribute('aria-pressed', state.layers[key] ? 'true' : 'false');
        applyChartLayers(state.assetData);
      });
    });

    // Pause / Resume auto-refresh
    const toggleAutoBtn = document.getElementById('btn-toggle-auto');
    if (toggleAutoBtn) {
      toggleAutoBtn.addEventListener('click', function () {
        state.autoRefreshPaused = !state.autoRefreshPaused;
        toggleAutoBtn.setAttribute('aria-pressed', state.autoRefreshPaused ? 'true' : 'false');
        const pauseIcon = document.getElementById('icon-pause');
        const playIcon = document.getElementById('icon-play');
        const label = document.getElementById('btn-toggle-auto-label');
        if (pauseIcon) pauseIcon.classList.toggle('is-hidden', state.autoRefreshPaused);
        if (playIcon) playIcon.classList.toggle('is-hidden', !state.autoRefreshPaused);
        if (label) label.textContent = state.autoRefreshPaused ? 'ทำงานต่อ' : 'หยุดชั่วคราว';
        updateCountdownDisplay();
        updateHeaderStatus();
      });
    }

    // Force refresh button
    const forceBtn = document.getElementById('btn-force-refresh');
    if (forceBtn) {
      forceBtn.addEventListener('click', function () {
        refreshAll(true);
      });
    }

    // Error banner actions
    const retryBtn = document.getElementById('btn-error-retry');
    if (retryBtn) {
      retryBtn.addEventListener('click', function () {
        hideErrorBanner();
        refreshAll(true);
      });
    }
    const dismissBtn = document.getElementById('btn-error-dismiss');
    if (dismissBtn) {
      dismissBtn.addEventListener('click', hideErrorBanner);
    }

    // News Asset filters
    document.querySelectorAll('[data-news-asset]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        const asset = btn.getAttribute('data-news-asset');
        if (!asset || asset === state.newsAssetFilter) return;
        state.newsAssetFilter = asset;
        document.querySelectorAll('[data-news-asset]').forEach(function (b) {
          b.classList.toggle('is-active', b.getAttribute('data-news-asset') === asset);
        });
        loadNews(false).catch(function (err) {
          showErrorBanner('โหลดข่าวสารไม่สำเร็จ: ' + (err.message || err));
        });
      });
    });

    // News Sentiment filters
    document.querySelectorAll('[data-news-sentiment]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        const sentiment = btn.getAttribute('data-news-sentiment');
        if (!sentiment || sentiment === state.newsSentimentFilter) return;
        state.newsSentimentFilter = sentiment;
        document.querySelectorAll('[data-news-sentiment]').forEach(function (b) {
          b.classList.toggle('is-active', b.getAttribute('data-news-sentiment') === sentiment);
        });
        loadNews(false).catch(function (err) {
          showErrorBanner('โหลดข่าวสารไม่สำเร็จ: ' + (err.message || err));
        });
      });
    });
  }

  function init() {
    syncActiveAssetUI();
    syncTimeframeUI();
    updateCountdownDisplay();
    bindEvents();
    startAutoRefreshTimer();
    refreshAll(false);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
