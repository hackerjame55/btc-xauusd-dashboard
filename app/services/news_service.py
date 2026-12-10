"""Parallel RSS news ingestion, ForexFactory economic calendar, Thai localization, and sentiment hub."""

from __future__ import annotations

import hashlib
import html
import logging
import re
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Optional

import requests

from app.config import (
    ASSET_TAG_PATTERNS,
    BEARISH_KEYWORDS,
    BULLISH_KEYWORDS,
    FOREXFACTORY_CALENDAR_URLS,
    FOREXFACTORY_CALENDAR_WEB_URL,
    FOREXFACTORY_THAI_EVENTS,
    GOOGLE_TRANSLATE_URL,
    HTTP_HEADERS,
    HTTP_TIMEOUT_SECONDS,
    IMPACT_TAG_PATTERNS,
    OFFLINE_THAI_PHRASE_MAP,
    RSS_FEEDS,
    TRANSLATE_TIMEOUT_SECONDS,
    TTL_CALENDAR,
    TTL_NEWS,
)

logger = logging.getLogger(__name__)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+")
_THAI_CHAR_RE = re.compile(r"[\u0E00-\u0E7F]")
_NEGATION_RE = re.compile(r"\b(?:no|not|never|without|fails?\s+to|unlikely\s+to)\s+$")

_ASSET_ORDER: tuple[str, ...] = ("BTC", "XAUUSD", "MACRO", "FOREXFACTORY")
_IMPACT_ORDER: tuple[str, ...] = (
    "FED/FOMC",
    "CPI/INFLATION",
    "ETF",
    "GEOPOLITICS",
    "REGULATION",
)

_ICT_TZ = timezone(timedelta(hours=7))
_THAI_WEEKDAYS = ("จ.", "อ.", "พ.", "พฤ.", "ศ.", "ส.", "อา.")
_THAI_MONTHS = (
    "",
    "ม.ค.",
    "ก.พ.",
    "มี.ค.",
    "เม.ย.",
    "พ.ค.",
    "มิ.ย.",
    "ก.ค.",
    "ส.ค.",
    "ก.ย.",
    "ต.ค.",
    "พ.ย.",
    "ธ.ค.",
)

_IMPACT_TH_MAP = {
    "High": "ผลกระทบสูง (กล่องแดง)",
    "Medium": "ผลกระทบปานกลาง (กล่องส้ม)",
    "Low": "ผลกระทบต่ำ",
    "Holiday": "วันหยุดตลาด",
}

# Precompiled regex patterns for performance
_COMPILED_ASSET_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    tag: [re.compile(pat, re.IGNORECASE) for pat in patterns]
    for tag, patterns in ASSET_TAG_PATTERNS.items()
}
_COMPILED_IMPACT_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    tag: [re.compile(pat, re.IGNORECASE) for pat in patterns]
    for tag, patterns in IMPACT_TAG_PATTERNS.items()
}
_COMPILED_OFFLINE_PHRASES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(rf"(?<!\w){re.escape(en)}(?!\w)", re.IGNORECASE), th)
    for en, th in sorted(OFFLINE_THAI_PHRASE_MAP, key=lambda kv: len(kv[0]), reverse=True)
]


def _compile_lexicon(lexicon: dict[str, float]) -> list[tuple[re.Pattern[str], float]]:
    compiled: list[tuple[re.Pattern[str], float]] = []
    for phrase, weight in sorted(lexicon.items(), key=lambda kv: len(kv[0]), reverse=True):
        escaped = re.escape(phrase)
        pat = re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)
        compiled.append((pat, float(weight)))
    return compiled


_COMPILED_BULLISH = _compile_lexicon(BULLISH_KEYWORDS)
_COMPILED_BEARISH = _compile_lexicon(BEARISH_KEYWORDS)

# Thread-safe caches
_NEWS_CACHE_LOCK = threading.RLock()
_NEWS_CACHE: dict[str, Any] = {
    "expires_at": 0.0,
    "items": None,
    "is_fallback": False,
    "updated_at": "",
}

_CALENDAR_CACHE_LOCK = threading.RLock()
_CALENDAR_CACHE: dict[str, Any] = {
    "expires_at": 0.0,
    "events": None,
    "is_fallback": False,
    "updated_at": "",
}

_TRANSLATION_CACHE_LOCK = threading.RLock()
_TRANSLATION_CACHE: dict[str, str] = {}
_TRANSLATION_CACHE_MAX = 600


def clear_news_cache() -> None:
    """Clear cached news feed, economic calendar, and translation cache (useful for tests)."""
    with _NEWS_CACHE_LOCK:
        _NEWS_CACHE["expires_at"] = 0.0
        _NEWS_CACHE["items"] = None
        _NEWS_CACHE["is_fallback"] = False
        _NEWS_CACHE["updated_at"] = ""
    with _CALENDAR_CACHE_LOCK:
        _CALENDAR_CACHE["expires_at"] = 0.0
        _CALENDAR_CACHE["events"] = None
        _CALENDAR_CACHE["is_fallback"] = False
        _CALENDAR_CACHE["updated_at"] = ""
    with _TRANSLATION_CACHE_LOCK:
        _TRANSLATION_CACHE.clear()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _has_thai(text: Optional[str]) -> bool:
    return bool(text and _THAI_CHAR_RE.search(text))


def _strip_html(text: Optional[str], max_len: int = 240) -> str:
    if not text:
        return ""
    unescaped = html.unescape(text)
    cleaned = _HTML_TAG_RE.sub(" ", unescaped)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if max_len > 0 and len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1].lower()
    return tag.lower()


def _parse_datetime(raw: Optional[str]) -> tuple[str, int]:
    """Parse RFC 2822 or ISO-8601 date string to (ISO UTC string, unix int seconds)."""
    now = datetime.now(timezone.utc)
    if not raw or not raw.strip():
        return now.strftime("%Y-%m-%dT%H:%M:%SZ"), int(now.timestamp())

    text = raw.strip()
    dt: Optional[datetime] = None

    try:
        dt = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        dt = None

    if dt is None:
        iso_candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
        try:
            dt = datetime.fromisoformat(iso_candidate)
        except ValueError:
            dt = None

    if dt is None:
        dt = now
    elif dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)

    return dt.strftime("%Y-%m-%dT%H:%M:%SZ"), int(dt.timestamp())


def format_thai_ict_time(dt_utc: datetime) -> str:
    """Format a UTC datetime into readable Thai ICT (UTC+7) string."""
    dt_th = dt_utc.astimezone(_ICT_TZ)
    wd = _THAI_WEEKDAYS[dt_th.weekday()]
    mo = _THAI_MONTHS[dt_th.month]
    return f"{wd} {dt_th.day} {mo} · {dt_th.strftime('%H:%M')} น."


# ---------------------------------------------------------------------------
# Thai Translation & Localization Engine
# ---------------------------------------------------------------------------


def _translate_google_single(text: str) -> Optional[str]:
    """Translate a single text block from EN to TH via free Google Translate endpoint."""
    clean = (text or "").strip()
    if not clean:
        return ""
    try:
        resp = requests.get(
            GOOGLE_TRANSLATE_URL,
            params={
                "client": "gtx",
                "sl": "en",
                "tl": "th",
                "dt": "t",
                "q": clean,
            },
            headers={"User-Agent": HTTP_HEADERS["User-Agent"]},
            timeout=TRANSLATE_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list) or not payload or not isinstance(payload[0], list):
            return None
        parts = [seg[0] for seg in payload[0] if isinstance(seg, list) and seg and isinstance(seg[0], str)]
        translated = "".join(parts).strip()
        return translated if translated else None
    except Exception as exc:
        logger.debug("Google Translate request failed: %s", exc)
        return None


def _offline_translate_financial_text(
    text: str,
    sentiment: str = "Neutral",
    asset_tags: Optional[list[str]] = None,
    impact_tags: Optional[list[str]] = None,
    is_summary: bool = False,
) -> str:
    """Deterministic Thai financial localization fallback when live translation is unavailable."""
    raw = (text or "").strip()
    if not raw:
        return ""
    if _has_thai(raw):
        return raw

    translated = raw
    for pat, th_val in _COMPILED_OFFLINE_PHRASES:
        translated = pat.sub(th_val, translated)

    # If the offline glossary replaced terms cleanly, keep it readable; otherwise wrap with clear Thai context
    if _has_thai(translated):
        return _WHITESPACE_RE.sub(" ", translated).strip()

    assets_str = ", ".join(asset_tags) if asset_tags else "ตลาดการเงิน"
    sent_th = {"Bullish": "เชิงบวก", "Bearish": "เชิงลบ"}.get(sentiment, "ทรงตัว/ติดตามใกล้ชิด")
    imp_str = f" ({', '.join(impact_tags)})" if impact_tags else ""
    if is_summary:
        return f"สรุปข่าว {assets_str}{imp_str} แนวโน้ม{sent_th}: {raw}"
    return f"[ข่าว {assets_str}] {raw}"


def translate_to_thai(
    text: str,
    use_network: bool = True,
    sentiment: str = "Neutral",
    asset_tags: Optional[list[str]] = None,
    impact_tags: Optional[list[str]] = None,
    is_summary: bool = False,
) -> str:
    """Translate English financial text into Thai with caching and deterministic offline fallback."""
    clean = (text or "").strip()
    if not clean:
        return ""
    if _has_thai(clean):
        return clean

    with _TRANSLATION_CACHE_LOCK:
        cached = _TRANSLATION_CACHE.get(clean)
        if cached:
            return cached

    translated: Optional[str] = None
    if use_network:
        translated = _translate_google_single(clean)

    if not translated:
        translated = _offline_translate_financial_text(
            clean,
            sentiment=sentiment,
            asset_tags=asset_tags,
            impact_tags=impact_tags,
            is_summary=is_summary,
        )

    with _TRANSLATION_CACHE_LOCK:
        if len(_TRANSLATION_CACHE) >= _TRANSLATION_CACHE_MAX:
            _TRANSLATION_CACHE.clear()
        _TRANSLATION_CACHE[clean] = translated

    return translated


def _batch_translate_texts(texts: list[str]) -> dict[str, str]:
    """Translate a list of unique English texts to Thai in small newline-delimited batches.

    Stops immediately if the first network batch fails (e.g. offline environment) so there
    is no wasted timeout latency.
    """
    results: dict[str, str] = {}
    pending: list[str] = []
    seen: set[str] = set()

    with _TRANSLATION_CACHE_LOCK:
        for t in texts:
            clean = (t or "").strip()
            if not clean or clean in seen or _has_thai(clean):
                continue
            seen.add(clean)
            if clean in _TRANSLATION_CACHE:
                results[clean] = _TRANSLATION_CACHE[clean]
            else:
                pending.append(clean)

    if not pending:
        return results

    # Group into small batches (~6 lines each, keeping URL length safe)
    batches: list[list[str]] = []
    cur: list[str] = []
    cur_len = 0
    for txt in pending[:50]:
        safe_txt = txt.replace("\n", " ").strip()
        if cur and (len(cur) >= 6 or cur_len + len(safe_txt) > 900):
            batches.append(cur)
            cur = []
            cur_len = 0
        cur.append(safe_txt)
        cur_len += len(safe_txt) + 1
    if cur:
        batches.append(cur)

    def _run_batch(batch: list[str]) -> dict[str, str]:
        joined = "\n".join(batch)
        tr = _translate_google_single(joined)
        if not tr:
            return {}
        lines = [ln.strip() for ln in tr.split("\n") if ln.strip()]
        if len(lines) == len(batch):
            return dict(zip(batch, lines))
        # Fallback to individual calls only for a small mismatched batch
        out: dict[str, str] = {}
        for orig in batch:
            single = _translate_google_single(orig)
            if single:
                out[orig] = single
        return out

    # Probe first batch before fanning out so offline environments bail out fast
    first_res = _run_batch(batches[0])
    if not first_res:
        return results
    results.update(first_res)

    if len(batches) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(batches) - 1)) as pool:
            futs = [pool.submit(_run_batch, b) for b in batches[1:]]
            for fut in as_completed(futs):
                try:
                    results.update(fut.result())
                except Exception:
                    pass

    with _TRANSLATION_CACHE_LOCK:
        if len(_TRANSLATION_CACHE) + len(results) > _TRANSLATION_CACHE_MAX:
            _TRANSLATION_CACHE.clear()
        _TRANSLATION_CACHE.update(results)

    return results


def _localize_news_items_to_thai(
    items: list[dict[str, Any]],
    use_network: bool = True,
) -> list[dict[str, Any]]:
    """Translate titles and summaries of news items to Thai while preserving title_en."""
    to_translate: list[str] = []
    for it in items:
        title = str(it.get("title") or "").strip()
        summary = str(it.get("summary") or "").strip()
        if title and not _has_thai(title):
            to_translate.append(title)
        if summary and not _has_thai(summary):
            to_translate.append(summary)

    live_map: dict[str, str] = _batch_translate_texts(to_translate) if (use_network and to_translate) else {}

    localized: list[dict[str, Any]] = []
    for it in items:
        copy_item = dict(it)
        raw_title = str(copy_item.get("title") or "").strip()
        raw_summary = str(copy_item.get("summary") or "").strip()
        title_en = str(copy_item.get("title_en") or "").strip()
        if not title_en and not _has_thai(raw_title):
            title_en = raw_title
        copy_item["title_en"] = title_en

        sentiment = str(copy_item.get("sentiment") or "Neutral")
        asset_tags = list(copy_item.get("asset_tags") or [])
        impact_tags = list(copy_item.get("impact_tags") or [])

        if raw_title and not _has_thai(raw_title):
            copy_item["title"] = live_map.get(raw_title) or _offline_translate_financial_text(
                raw_title,
                sentiment=sentiment,
                asset_tags=asset_tags,
                impact_tags=impact_tags,
                is_summary=False,
            )

        if raw_summary and not _has_thai(raw_summary):
            copy_item["summary"] = live_map.get(raw_summary) or _offline_translate_financial_text(
                raw_summary,
                sentiment=sentiment,
                asset_tags=asset_tags,
                impact_tags=impact_tags,
                is_summary=True,
            )

        copy_item["is_translated"] = True
        localized.append(copy_item)

    return localized


# ---------------------------------------------------------------------------
# Sentiment & Tagging
# ---------------------------------------------------------------------------


def _score_text_lexicon(text: str) -> tuple[float, float]:
    """Score bullish and bearish weighted matches with basic negation handling."""
    if not text:
        return 0.0, 0.0

    bull = 0.0
    bear = 0.0

    for pat, weight in _COMPILED_BULLISH:
        for m in pat.finditer(text):
            prefix = text[max(0, m.start() - 24) : m.start()].lower()
            if _NEGATION_RE.search(prefix):
                bear += weight * 0.7
            else:
                bull += weight

    for pat, weight in _COMPILED_BEARISH:
        for m in pat.finditer(text):
            prefix = text[max(0, m.start() - 24) : m.start()].lower()
            if _NEGATION_RE.search(prefix):
                bull += weight * 0.6
            else:
                bear += weight

    return bull, bear


def classify_sentiment(title: str, summary: str = "") -> tuple[str, float]:
    """Classify financial headline/summary sentiment.

    Returns:
        tuple[str, float]: ("Bullish"|"Bearish"|"Neutral", score in [-1.0, 1.0])
    """
    title_bull, title_bear = _score_text_lexicon(title or "")
    sum_bull, sum_bear = _score_text_lexicon(summary or "")

    bull_total = 1.5 * title_bull + 1.0 * sum_bull
    bear_total = 1.5 * title_bear + 1.0 * sum_bear

    if bull_total == 0.0 and bear_total == 0.0:
        return "Neutral", 0.0

    raw_score = (bull_total - bear_total) / (bull_total + bear_total + 1.5)
    score = round(max(-1.0, min(1.0, raw_score)), 3)

    if score >= 0.15:
        label = "Bullish"
    elif score <= -0.15:
        label = "Bearish"
    else:
        label = "Neutral"
    return label, score


def extract_tags(
    title: str,
    summary: str = "",
    default_asset: str = "MACRO",
) -> tuple[list[str], list[str]]:
    """Extract asset tags (BTC, XAUUSD, MACRO, FOREXFACTORY) and impact catalyst tags."""
    combined = f"{title or ''} {summary or ''}"

    asset_tags: list[str] = []
    for asset in ("BTC", "XAUUSD", "MACRO"):
        patterns = _COMPILED_ASSET_PATTERNS.get(asset, [])
        if any(p.search(combined) for p in patterns):
            asset_tags.append(asset)

    default_norm = (default_asset or "").strip().upper()
    if default_norm == "FOREXFACTORY":
        if "MACRO" not in asset_tags:
            asset_tags.append("MACRO")
        asset_tags.append("FOREXFACTORY")
    elif not asset_tags and default_norm in ("BTC", "XAUUSD", "MACRO"):
        asset_tags.append(default_norm)
    elif default_norm in ("BTC", "XAUUSD") and default_norm not in asset_tags:
        if asset_tags == ["MACRO"]:
            asset_tags.insert(0, default_norm)

    impact_tags: list[str] = []
    for tag in _IMPACT_ORDER:
        patterns = _COMPILED_IMPACT_PATTERNS.get(tag, [])
        if any(p.search(combined) for p in patterns):
            impact_tags.append(tag)

    return asset_tags, impact_tags


def _make_item_id(url: str, title: str) -> str:
    key = (url or "").strip() or (title or "").strip().lower()
    return hashlib.sha1(key.encode("utf-8", errors="ignore")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# ForexFactory Economic Calendar Service
# ---------------------------------------------------------------------------


def _localize_forexfactory_event(
    title_en: str,
    country: str,
    impact: str,
) -> tuple[str, str, list[str]]:
    """Map a ForexFactory event title to Thai title, BTC/XAUUSD impact note, and affected assets."""
    low = (title_en or "").strip().lower()
    ccy = (country or "USD").strip().upper()

    affected = ["XAUUSD", "BTC"] if ccy == "USD" else ["XAUUSD", "BTC"] if impact == "High" else ["XAUUSD"]

    for keyword, th_title, th_note in FOREXFACTORY_THAI_EVENTS:
        if keyword in low:
            suffix = ""
            if "m/m" in low and "รายเดือน" not in th_title:
                suffix = " (รายเดือน m/m)"
            elif "y/y" in low and "รายปี" not in th_title:
                suffix = " (รายปี y/y)"
            elif "q/q" in low and "รายไตรมาส" not in th_title:
                suffix = " (รายไตรมาส q/q)"
            prefix = f"[{ccy}] " if ccy != "USD" else ""
            return f"{prefix}{th_title}{suffix}", th_note, affected

    fallback_title = _offline_translate_financial_text(title_en, asset_tags=["MACRO"])
    if not _has_thai(fallback_title):
        fallback_title = f"ตัวเลขเศรษฐกิจ {ccy}: {title_en}"
    elif ccy != "USD" and not fallback_title.startswith(f"[{ccy}]"):
        fallback_title = f"[{ccy}] {fallback_title}"

    if ccy == "USD":
        note = (
            "ตัวเลขเศรษฐกิจสหรัฐฯ สำคัญจาก ForexFactory ส่งผลโดยตรงต่อดัชนีดอลลาร์ (DXY), "
            "ราคาทองคำ (XAUUSD) และความผันผวนของ BTC"
        )
    else:
        note = (
            f"ข่าวเศรษฐกิจสำคัญสกุลเงิน {ccy} ระดับ {impact} Impact "
            "อาจส่งผลต่อสภาพคล่องโลกและกระแสเงินในทองคำ (XAUUSD) และ BTC"
        )

    return fallback_title, note, affected


def _normalize_ff_impact(raw_impact: Any) -> str:
    val = str(raw_impact or "").strip().lower()
    if val in ("high", "red", "3"):
        return "High"
    if val in ("medium", "orange", "moderate", "2"):
        return "Medium"
    if val in ("low", "yellow", "1"):
        return "Low"
    if "holiday" in val:
        return "Holiday"
    return "Low"


def _is_relevant_ff_event(country: str, impact: str) -> bool:
    """Keep USD High/Medium impact events plus High impact global macro events."""
    ccy = (country or "").strip().upper()
    if impact == "High" and ccy in ("USD", "EUR", "GBP", "JPY", "CNY", "CHF", "AUD", "CAD", "ALL"):
        return True
    if impact == "Medium" and ccy == "USD":
        return True
    return False


_FF_NUMBER_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*([KMBT%])?", re.IGNORECASE)
_INVERSE_USD_KEYWORDS: tuple[str, ...] = (
    "unemployment claims",
    "jobless claims",
    "continuing claims",
    "unemployment rate",
    "job cuts",
)


def _parse_ff_number(raw: Any) -> Optional[float]:
    """Parse ForexFactory numeric string (e.g. '2.7%', '218K', '-0.3%', '1.2M') to float."""
    text = str(raw or "").replace(",", "").strip()
    if not text:
        return None
    m = _FF_NUMBER_RE.search(text)
    if not m:
        return None
    try:
        val = float(m.group(1))
    except ValueError:
        return None
    suffix = (m.group(2) or "").upper()
    mult = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}.get(suffix, 1.0)
    return val * mult


def _higher_is_bullish_for_gold_btc(title_en: str, country: str) -> bool:
    """Return True if a higher-than-expected figure is typically Bullish for XAUUSD & BTC."""
    low = (title_en or "").strip().lower()
    ccy = (country or "USD").strip().upper()
    is_inverse = any(k in low for k in _INVERSE_USD_KEYWORDS)
    if ccy == "USD":
        # Stronger US inflation/jobs/rates -> stronger USD -> Bearish XAUUSD & BTC
        # Higher US unemployment/jobless claims -> weaker USD -> Bullish XAUUSD & BTC
        return is_inverse
    if ccy == "CNY":
        # Stronger China data generally boosts physical gold & global risk appetite
        return not is_inverse
    # For EUR/GBP/JPY/CHF/AUD/CAD, stronger non-USD currency weakens DXY -> mildly Bullish XAUUSD/BTC
    return not is_inverse


def evaluate_forexfactory_event(
    event: dict[str, Any],
    now_utc: Optional[datetime] = None,
) -> dict[str, Any]:
    """Evaluate a ForexFactory event's numeric release (Actual vs Forecast / Forecast vs Previous)
    into a Bullish/Bearish/Neutral impact assessment for XAUUSD & BTC."""
    ref_utc = now_utc or datetime.now(timezone.utc)
    now_ict_date = ref_utc.astimezone(_ICT_TZ).date()

    event_ts = int(event.get("event_ts") or 0)
    ev_dt_ict = datetime.fromtimestamp(event_ts, tz=timezone.utc).astimezone(_ICT_TZ)
    is_today = ev_dt_ict.date() == now_ict_date

    title_en = str(event.get("title_en") or "")
    country = str(event.get("country") or "USD").upper()
    impact = str(event.get("impact") or "Medium")
    actual_str = str(event.get("actual") or "").strip()
    forecast_str = str(event.get("forecast") or "").strip()
    previous_str = str(event.get("previous") or "").strip()

    actual_num = _parse_ff_number(actual_str)
    forecast_num = _parse_ff_number(forecast_str)
    previous_num = _parse_ff_number(previous_str)

    higher_is_bull = _higher_is_bullish_for_gold_btc(title_en, country)
    is_high = impact == "High"

    sentiment = "Neutral"
    score = 0.0
    mode = "pending"
    summary_th = ""

    if actual_num is not None and (forecast_num is not None or previous_num is not None):
        mode = "actual_vs_forecast"
        bench = forecast_num if forecast_num is not None else previous_num
        assert bench is not None
        bench_text = f"คาดการณ์ {forecast_str}" if forecast_num is not None else f"ครั้งก่อน {previous_str}"
        prev_suffix = f", ครั้งก่อน {previous_str}" if (forecast_num is not None and previous_str) else ""
        diff = actual_num - bench
        eps = max(1e-6, abs(bench) * 0.005)

        if abs(diff) <= eps:
            sentiment = "Neutral"
            score = 0.0
            summary_th = (
                f"ประกาศจริง {actual_str} (ตรงตาม{bench_text}{prev_suffix}) "
                "→ ตลาดรับรู้ตามคาด แนวโน้มทรงตัว (Neutral) สำหรับ XAUUSD และ BTC"
            )
        else:
            is_higher = diff > 0
            is_bullish = is_higher if higher_is_bull else (not is_higher)
            rel = min(1.0, abs(diff) / max(abs(bench), 1.0))
            base_mag = 0.52 if is_high else 0.30
            mag = min(0.85, base_mag + 0.30 * rel)
            sentiment = "Bullish" if is_bullish else "Bearish"
            score = round(mag if is_bullish else -mag, 3)

            cmp_word = "สูงกว่าคาด" if is_higher else "ต่ำกว่าคาด"
            if country == "USD":
                usd_effect = "กดดัน USD อ่อนค่า" if is_bullish else "หนุน USD แข็งค่า"
            else:
                usd_effect = f"หนุนสภาพคล่อง/กดดันดอลลาร์ ({country})" if is_bullish else f"กดดันสินทรัพย์เสี่ยง ({country})"
            dir_th = "สัญญาณบวก (Bullish) ต่อ XAUUSD และ BTC" if is_bullish else "แรงกดดัน (Bearish) ต่อ XAUUSD และ BTC"
            summary_th = (
                f"ประกาศจริง {actual_str} ({cmp_word}จาก{bench_text}{prev_suffix}) "
                f"→ {usd_effect} ประเมินเป็น{dir_th}"
            )
    elif forecast_num is not None and previous_num is not None:
        mode = "forecast_vs_previous"
        diff = forecast_num - previous_num
        eps = max(1e-6, abs(previous_num) * 0.005)
        time_hint = ev_dt_ict.strftime("%H:%M น.") if is_today else str(event.get("time_th") or "")

        if abs(diff) <= eps:
            sentiment = "Neutral"
            score = 0.0
            summary_th = (
                f"รอประกาศ {time_hint} · คาดการณ์ {forecast_str} (ทรงตัวเท่าครั้งก่อน {previous_str}) "
                "→ ตลาดรอดูตัวเลขจริงเทียบคาดการณ์เพื่อเลือกทิศทาง XAUUSD และ BTC"
            )
        else:
            is_higher = diff > 0
            is_bullish = is_higher if higher_is_bull else (not is_higher)
            base_mag = 0.30 if is_high else 0.18
            sentiment = "Bullish" if is_bullish else "Bearish"
            score = round(base_mag if is_bullish else -base_mag, 3)

            trend_word = "คาดปรับเพิ่มขึ้น" if is_higher else "คาดชะลอตัวลง"
            dir_th = "ประเมินเบื้องต้นเชิงบวก (Bullish) ต่อ XAUUSD และ BTC" if is_bullish else "ประเมินเบื้องต้นเชิงกดดัน (Bearish) ต่อ XAUUSD และ BTC"
            summary_th = (
                f"รอประกาศ {time_hint} · คาดการณ์ {forecast_str} เทียบครั้งก่อน {previous_str} ({trend_word}) "
                f"→ {dir_th}"
            )
    else:
        mode = "pending"
        sentiment = "Neutral"
        score = 0.0
        time_hint = ev_dt_ict.strftime("%H:%M น.") if is_today else str(event.get("time_th") or "")
        summary_th = (
            f"กำหนดการ {time_hint} · ไม่มีตัวเลขคาดการณ์ (เน้นถ้อยแถลง/นโยบาย) "
            "→ จับตาโทนคำแถลง Dovish/Hawkish ซึ่งมักทำให้ XAUUSD และ BTC ผันผวนแรง"
        )

    enriched = dict(event)
    enriched["actual"] = actual_str
    enriched["is_today"] = is_today
    enriched["evaluation_sentiment"] = sentiment
    enriched["evaluation_score"] = score
    enriched["evaluation_mode"] = mode
    enriched["evaluation_summary_th"] = summary_th
    return enriched


def build_today_ff_news_items(calendar_events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert today's ForexFactory economic events into evaluated Thai NewsItems for the Sentiment Hub."""
    today_events = [ev for ev in calendar_events if ev.get("is_today")]
    items: list[dict[str, Any]] = []
    now_ts = int(time.time())

    for ev in today_events:
        actual = str(ev.get("actual") or "").strip()
        forecast = str(ev.get("forecast") or "").strip()
        previous = str(ev.get("previous") or "").strip()
        mode = str(ev.get("evaluation_mode") or "pending")
        title_th = str(ev.get("title") or ev.get("title_en") or "")
        title_en = str(ev.get("title_en") or "")

        if actual:
            nums = f"จริง {actual}" + (f" vs คาด {forecast}" if forecast else (f" vs ก่อน {previous}" if previous else ""))
            headline = f"[ตัวเลขวันนี้ · ประกาศแล้ว] {title_th} ({nums})"
            headline_en = f"[Today Actual] {title_en} (Actual: {actual}, Forecast: {forecast or '—'}, Prev: {previous or '—'})"
        elif forecast:
            nums = f"คาด {forecast}" + (f" vs ก่อน {previous}" if previous else "")
            headline = f"[ตัวเลขวันนี้ · รอประกาศ] {title_th} ({nums})"
            headline_en = f"[Today Forecast] {title_en} (Forecast: {forecast}, Prev: {previous or '—'})"
        else:
            headline = f"[ข่าวสำคัญวันนี้] {title_th}"
            headline_en = f"[Today Event] {title_en}"

        _, impact_tags = extract_tags(title_en, "", default_asset="FOREXFACTORY")
        if "TODAY DATA" not in impact_tags:
            impact_tags.insert(0, "TODAY DATA")

        asset_tags: list[str] = []
        for sym in ev.get("affected_assets") or ["XAUUSD", "BTC"]:
            up = str(sym).upper()
            if up not in asset_tags:
                asset_tags.append(up)
        for extra in ("MACRO", "FOREXFACTORY"):
            if extra not in asset_tags:
                asset_tags.append(extra)
        # Canonical ordering matching _ASSET_ORDER
        asset_tags = [a for a in _ASSET_ORDER if a in asset_tags]

        ev_ts = int(ev.get("event_ts") or now_ts)
        # Keep today's ForexFactory evaluations prominent near the top of the feed
        pub_ts = min(ev_ts, now_ts) if actual else now_ts
        pub_iso = datetime.fromtimestamp(pub_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        items.append(
            {
                "id": f"ff-today-{ev['id']}",
                "title": headline,
                "title_en": headline_en,
                "url": ev.get("url") or FOREXFACTORY_CALENDAR_WEB_URL,
                "source": "ForexFactory (ตัวเลขวันนี้)",
                "published_at": pub_iso,
                "published_ts": pub_ts,
                "asset_tags": asset_tags,
                "sentiment": str(ev.get("evaluation_sentiment") or "Neutral"),
                "sentiment_score": float(ev.get("evaluation_score") or 0.0),
                "impact_tags": impact_tags,
                "summary": str(ev.get("evaluation_summary_th") or ev.get("impact_note_th") or ""),
                "is_translated": True,
                "ff_metrics": {
                    "country": ev.get("country") or "USD",
                    "impact": ev.get("impact") or "Medium",
                    "impact_th": ev.get("impact_th") or "",
                    "actual": actual,
                    "forecast": forecast,
                    "previous": previous,
                    "time_th": ev.get("time_th") or "",
                    "evaluation_mode": mode,
                    "is_today": True,
                },
            }
        )

    return items


def compute_today_ff_summary(calendar_events: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize numeric macro evaluation across today's ForexFactory releases (ICT date)."""
    now_ict = datetime.now(_ICT_TZ)
    date_th = f"{_THAI_WEEKDAYS[now_ict.weekday()]} {now_ict.day} {_THAI_MONTHS[now_ict.month]}"
    today_events = [ev for ev in calendar_events if ev.get("is_today")]
    total = len(today_events)
    released = sum(1 for ev in today_events if str(ev.get("actual") or "").strip())
    upcoming = total - released
    high_today = sum(1 for ev in today_events if ev.get("impact") == "High")
    bull = sum(1 for ev in today_events if ev.get("evaluation_sentiment") == "Bullish")
    bear = sum(1 for ev in today_events if ev.get("evaluation_sentiment") == "Bearish")
    neut = total - bull - bear

    if total == 0:
        return {
            "date_th": date_th,
            "total": 0,
            "released_count": 0,
            "upcoming_count": 0,
            "high_impact_today": 0,
            "bullish": 0,
            "bearish": 0,
            "neutral": 0,
            "score": 0.0,
            "label": "Neutral",
            "summary_th": f"วันนี้ ({date_th}) ไม่มีข่าวเศรษฐกิจระดับ High/Medium จาก ForexFactory (ใช้ข่าวตลาดทั่วไปในการประเมิน)",
        }

    # Weight actual releases 1.5x compared to pre-release forecasts
    w_sum = 0.0
    v_sum = 0.0
    for ev in today_events:
        w = 1.5 if str(ev.get("actual") or "").strip() else 1.0
        if ev.get("impact") == "High":
            w *= 1.3
        v_sum += w * float(ev.get("evaluation_score") or 0.0)
        w_sum += w

    score = round(max(-100.0, min(100.0, (v_sum / max(w_sum, 1e-6)) * 100.0)), 1)
    if score >= 12.0:
        label = "Bullish"
        verdict = "ภาพรวมตัวเลขวันนี้หนุนฝั่งซื้อ (Bullish) ต่อ XAUUSD และ BTC"
    elif score <= -12.0:
        label = "Bearish"
        verdict = "ภาพรวมตัวเลขวันนี้กดดันฝั่งขาย (Bearish) ต่อ XAUUSD และ BTC"
    else:
        label = "Neutral"
        verdict = "ภาพรวมตัวเลขวันนี้ผสมผสาน/ทรงตัว (Neutral) รอความชัดเจนหลังประกาศ"

    summary_th = (
        f"วันนี้ ({date_th}) มี {total} ข่าวเศรษฐกิจ ForexFactory "
        f"(ประกาศแล้ว {released} · รอประกาศ {upcoming}) — {verdict}"
    )

    return {
        "date_th": date_th,
        "total": total,
        "released_count": released,
        "upcoming_count": upcoming,
        "high_impact_today": high_today,
        "bullish": bull,
        "bearish": bear,
        "neutral": neut,
        "score": score,
        "label": label,
        "summary_th": summary_th,
    }


def parse_forexfactory_json(raw_events: Any) -> list[dict[str, Any]]:
    """Parse Faireconomy/ForexFactory weekly JSON calendar feed into normalized & evaluated Thai events."""
    if not isinstance(raw_events, list):
        return []

    events: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    now_utc = datetime.now(timezone.utc)

    for row in raw_events:
        if not isinstance(row, dict):
            continue
        title_en = str(row.get("title") or "").strip()
        country = str(row.get("country") or "").strip().upper()
        impact = _normalize_ff_impact(row.get("impact"))
        if not title_en or not _is_relevant_ff_event(country, impact):
            continue

        event_at, event_ts = _parse_datetime(str(row.get("date") or ""))
        dt_utc = datetime.fromtimestamp(event_ts, tz=timezone.utc)
        time_th = format_thai_ict_time(dt_utc)

        title_th, impact_note_th, affected_assets = _localize_forexfactory_event(
            title_en, country, impact
        )
        ev_id = _make_item_id(f"ff-{country}-{event_ts}-{title_en}", title_en)
        if ev_id in seen_ids:
            continue
        seen_ids.add(ev_id)

        base_ev = {
            "id": ev_id,
            "title": title_th,
            "title_en": title_en,
            "country": country or "USD",
            "impact": impact,
            "impact_th": _IMPACT_TH_MAP.get(impact, impact),
            "event_at": event_at,
            "event_ts": event_ts,
            "time_th": time_th,
            "actual": str(row.get("actual") or "").strip(),
            "forecast": str(row.get("forecast") or "").strip(),
            "previous": str(row.get("previous") or "").strip(),
            "affected_assets": affected_assets,
            "impact_note_th": impact_note_th,
            "url": FOREXFACTORY_CALENDAR_WEB_URL,
        }
        events.append(evaluate_forexfactory_event(base_ev, now_utc=now_utc))

    events.sort(key=lambda e: int(e["event_ts"]))
    return events


def parse_forexfactory_xml(xml_content: str) -> list[dict[str, Any]]:
    """Parse Faireconomy/ForexFactory XML calendar feed into normalized Thai events."""
    if not xml_content or not xml_content.strip():
        return []
    try:
        root = ET.fromstring(xml_content.strip())
    except ET.ParseError as exc:
        logger.debug("ForexFactory XML parse failed: %s", exc)
        return []

    raw_rows: list[dict[str, Any]] = []
    for ev in root.iter():
        if _local_tag(ev.tag) != "event":
            continue
        row: dict[str, str] = {}
        for child in ev:
            row[_local_tag(child.tag)] = (child.text or "").strip()

        date_str = row.get("date", "")
        time_str = row.get("time", "")
        iso_date = ""
        if date_str:
            # Typical FF XML format: date="12-10-2026", time="8:30am" (US Eastern -> approximate UTC+5 offset)
            combined = f"{date_str} {time_str}".strip()
            for fmt in ("%m-%d-%Y %I:%M%p", "%m-%d-%Y %H:%M", "%m-%d-%Y"):
                try:
                    dt_naive = datetime.strptime(combined, fmt)
                    # FF XML defaults to EST/EDT (~UTC-5)
                    dt_utc = (dt_naive + timedelta(hours=5)).replace(tzinfo=timezone.utc)
                    iso_date = dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
                    break
                except ValueError:
                    continue

        raw_rows.append(
            {
                "title": row.get("title", ""),
                "country": row.get("country", ""),
                "impact": row.get("impact", ""),
                "date": iso_date,
                "actual": row.get("actual", ""),
                "forecast": row.get("forecast", ""),
                "previous": row.get("previous", ""),
            }
        )

    return parse_forexfactory_json(raw_rows)


def _build_fallback_calendar() -> list[dict[str, Any]]:
    """Curated realistic ForexFactory High/Medium impact USD economic events (including today ICT)."""
    now_utc = datetime.now(timezone.utc)
    now_ict = now_utc.astimezone(_ICT_TZ)
    today_start_ict = now_ict.replace(hour=0, minute=0, second=0, microsecond=0)

    # Tuple: (title_en, ccy, impact, day_offset, hour_ict, min_ict, actual, forecast, previous)
    schedule = [
        ("Unemployment Claims", "USD", "Medium", 0, 19, 30, "224K", "218K", "215K"),
        ("Core CPI m/m", "USD", "High", 0, 20, 30, "0.2%", "0.3%", "0.3%"),
        ("CPI y/y", "USD", "High", 0, 20, 30, "", "2.7%", "2.6%"),
        ("Core PPI m/m", "USD", "High", 1, 20, 30, "", "0.2%", "0.3%"),
        ("Federal Funds Rate", "USD", "High", 2, 2, 0, "", "4.50%", "4.75%"),
        ("FOMC Press Conference", "USD", "High", 2, 2, 30, "", "", ""),
        ("Non-Farm Employment Change", "USD", "High", 3, 20, 30, "", "185K", "192K"),
        ("ISM Services PMI", "USD", "Medium", 4, 22, 0, "", "53.2", "52.8"),
    ]

    events: list[dict[str, Any]] = []
    for title_en, ccy, impact, day_off, hr, mn, actual, forecast, previous in schedule:
        dt_ict = today_start_ict + timedelta(days=day_off, hours=hr, minutes=mn)
        dt_utc = dt_ict.astimezone(timezone.utc)
        event_ts = int(dt_utc.timestamp())
        event_at = dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        title_th, note_th, affected = _localize_forexfactory_event(title_en, ccy, impact)
        base_ev = {
            "id": _make_item_id(f"ff-fb-{title_en}", title_en),
            "title": title_th,
            "title_en": title_en,
            "country": ccy,
            "impact": impact,
            "impact_th": _IMPACT_TH_MAP.get(impact, impact),
            "event_at": event_at,
            "event_ts": event_ts,
            "time_th": format_thai_ict_time(dt_utc),
            "actual": actual,
            "forecast": forecast,
            "previous": previous,
            "affected_assets": affected,
            "impact_note_th": note_th,
            "url": FOREXFACTORY_CALENDAR_WEB_URL,
        }
        events.append(evaluate_forexfactory_event(base_ev, now_utc=now_utc))

    events.sort(key=lambda e: int(e["event_ts"]))
    return events


def _fetch_forexfactory_calendar(force_refresh: bool = False) -> tuple[list[dict[str, Any]], bool, str]:
    now = time.monotonic()
    if not force_refresh:
        with _CALENDAR_CACHE_LOCK:
            if _CALENDAR_CACHE["events"] is not None and now < _CALENDAR_CACHE["expires_at"]:
                return (
                    list(_CALENDAR_CACHE["events"]),
                    bool(_CALENDAR_CACHE["is_fallback"]),
                    str(_CALENDAR_CACHE["updated_at"]),
                )

    collected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for feed in FOREXFACTORY_CALENDAR_URLS:
        # Skip XML fallback if JSON feeds already produced events
        if feed["format"] == "xml" and collected:
            break
        try:
            resp = requests.get(
                feed["url"],
                headers=HTTP_HEADERS,
                timeout=HTTP_TIMEOUT_SECONDS,
            )
            resp.raise_for_status()
            if feed["format"] == "json":
                parsed = parse_forexfactory_json(resp.json())
            else:
                parsed = parse_forexfactory_xml(resp.text)

            for ev in parsed:
                if ev["id"] not in seen_ids:
                    seen_ids.add(ev["id"])
                    collected.append(ev)
        except Exception as exc:
            logger.debug("ForexFactory calendar feed %s failed: %s", feed["name"], exc)

    if collected:
        collected.sort(key=lambda e: int(e["event_ts"]))
        events = collected[:40]
        is_fallback = False
    else:
        events = _build_fallback_calendar()
        is_fallback = True

    updated_at = _utc_now_iso()
    with _CALENDAR_CACHE_LOCK:
        _CALENDAR_CACHE["events"] = list(events)
        _CALENDAR_CACHE["is_fallback"] = is_fallback
        _CALENDAR_CACHE["updated_at"] = updated_at
        _CALENDAR_CACHE["expires_at"] = time.monotonic() + TTL_CALENDAR

    return events, is_fallback, updated_at


def get_forexfactory_calendar(
    impact: str = "ALL",
    country: str = "ALL",
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Return ForexFactory high/medium impact economic calendar events localized in Thai."""
    events, is_fallback, updated_at = _fetch_forexfactory_calendar(force_refresh=force_refresh)

    imp_filter = (impact or "ALL").strip().upper()
    ccy_filter = (country or "ALL").strip().upper()

    filtered = events
    if imp_filter != "ALL":
        filtered = [e for e in filtered if str(e.get("impact", "")).upper() == imp_filter]
    if ccy_filter != "ALL":
        filtered = [e for e in filtered if str(e.get("country", "")).upper() == ccy_filter]

    high_count = sum(1 for e in events if e.get("impact") == "High")
    return {
        "events": filtered,
        "total": len(filtered),
        "high_impact_count": high_count,
        "is_fallback": is_fallback,
        "updated_at": updated_at,
    }


# ---------------------------------------------------------------------------
# RSS News Parsing, Deduplication & Curated Thai Fallback
# ---------------------------------------------------------------------------


def parse_rss_xml(
    xml_content: str,
    feed_name: str,
    default_asset: str,
) -> list[dict[str, Any]]:
    """Parse RSS 2.0 or Atom XML string into normalized news item dicts."""
    if not xml_content or not xml_content.strip():
        return []

    try:
        root = ET.fromstring(xml_content.strip())
    except ET.ParseError as exc:
        logger.debug("XML parse failed for %s: %s", feed_name, exc)
        return []

    root_name = _local_tag(root.tag)
    raw_entries: list[ET.Element] = []

    if root_name == "feed":
        raw_entries = [el for el in root if _local_tag(el.tag) == "entry"]
    else:
        for el in root.iter():
            if _local_tag(el.tag) == "item":
                raw_entries.append(el)

    parsed_items: list[dict[str, Any]] = []
    for entry in raw_entries:
        title_raw = ""
        url = ""
        summary_raw = ""
        pub_raw = ""
        source_name = feed_name

        for child in entry:
            tag = _local_tag(child.tag)
            text_val = (child.text or "").strip()

            if tag == "title" and not title_raw:
                title_raw = text_val
            elif tag == "link":
                href = (child.attrib.get("href") or "").strip()
                rel = (child.attrib.get("rel") or "alternate").strip().lower()
                if href:
                    if not url or rel == "alternate":
                        url = href
                elif text_val and not url:
                    url = text_val
            elif tag in ("description", "summary", "content") and not summary_raw:
                summary_raw = text_val
            elif tag in ("pubdate", "published", "updated", "date") and not pub_raw:
                pub_raw = text_val
            elif tag == "source":
                if text_val:
                    source_name = text_val

        title = _strip_html(title_raw, max_len=240)
        if not title:
            continue

        if source_name and title.endswith(f" - {source_name}"):
            title = title[: -(len(source_name) + 3)].strip()

        summary = _strip_html(summary_raw, max_len=240)
        if summary.lower() == title.lower():
            summary = ""

        published_at, published_ts = _parse_datetime(pub_raw)
        sentiment, sentiment_score = classify_sentiment(title, summary)
        asset_tags, impact_tags = extract_tags(title, summary, default_asset=default_asset)

        parsed_items.append(
            {
                "id": _make_item_id(url, title),
                "title": title,
                "title_en": title,
                "url": url or "https://news.google.com/",
                "source": source_name or feed_name,
                "published_at": published_at,
                "published_ts": published_ts,
                "asset_tags": asset_tags,
                "sentiment": sentiment,
                "sentiment_score": sentiment_score,
                "impact_tags": impact_tags,
                "summary": summary,
                "is_translated": _has_thai(title),
            }
        )

    return parsed_items


def _normalize_title_tokens(title: str) -> set[str]:
    stop = {"the", "a", "an", "to", "of", "in", "on", "for", "and", "as", "at", "by", "with", "is"}
    tokens = {t for t in _WORD_TOKEN_RE.findall((title or "").lower()) if len(t) > 2 and t not in stop}
    return tokens


def deduplicate_news_items(items: list[dict[str, Any]], similarity_threshold: float = 0.72) -> list[dict[str, Any]]:
    """Deduplicate exact and near-duplicate headlines, keeping the newest version."""
    sorted_items = sorted(items, key=lambda x: int(x.get("published_ts", 0)), reverse=True)
    kept: list[dict[str, Any]] = []
    seen_exact: set[str] = set()
    seen_token_sets: list[set[str]] = []

    for item in sorted_items:
        cmp_title = item.get("title_en") or item.get("title") or ""
        norm_exact = re.sub(r"[^a-z0-9\u0E00-\u0E7F]+", " ", cmp_title.lower()).strip()
        if not norm_exact or norm_exact in seen_exact:
            continue

        tokens = _normalize_title_tokens(cmp_title)
        is_dup = False
        if len(tokens) >= 4:
            for prev_tokens in seen_token_sets:
                if not prev_tokens:
                    continue
                inter = len(tokens & prev_tokens)
                union = len(tokens | prev_tokens)
                if union > 0 and (inter / union) >= similarity_threshold:
                    is_dup = True
                    break

        if is_dup:
            continue

        seen_exact.add(norm_exact)
        seen_token_sets.append(tokens)
        kept.append(item)

    return kept


def _fetch_single_feed(feed: dict[str, str]) -> list[dict[str, Any]]:
    resp = requests.get(
        feed["url"],
        headers=HTTP_HEADERS,
        timeout=HTTP_TIMEOUT_SECONDS,
    )
    resp.raise_for_status()
    return parse_rss_xml(
        resp.text,
        feed_name=feed["name"],
        default_asset=feed["default_asset"],
    )


def _build_fallback_news() -> list[dict[str, Any]]:
    """Curated realistic Thai fallback headlines (including ForexFactory highlights) when offline."""
    now_ts = int(time.time())
    # Tuple: (title_th, summary_th, title_en, summary_en, source, default_asset, url, age_sec)
    curated = [
        (
            "เงินทุนไหลเข้า Spot Bitcoin ETF พุ่งแรง รับความต้องการจากนักลงทุนสถาบันต่อเนื่อง",
            "กองทุน Spot Bitcoin ETF มียอดเงินไหลเข้าสุทธิต่อเนื่อง นำโดย BlackRock IBIT ช่วยหนุนบรรยากาศเชิงบวกของ BTC บนกระดานเทรดหลัก",
            "Bitcoin Spot ETF Inflows Surge as Institutional Demand Accelerates",
            "Spot Bitcoin ETFs logged consecutive net inflows led by BlackRock IBIT, lifting BTC sentiment across major exchanges.",
            "CoinDesk",
            "BTC",
            "https://www.coindesk.com/",
            15 * 60,
        ),
        (
            "[ForexFactory] จับตาข่าวกล่องแดงสหรัฐฯ สัปดาห์นี้: CPI เงินเฟ้อ และมติดอกเบี้ย FOMC",
            "ปฏิทิน ForexFactory ระบุเหตุการณ์ High Impact ของ USD ต่อเนื่องตลอดสัปดาห์ ซึ่งคาดว่าจะสร้างความผันผวนสูงให้กับทั้ง XAUUSD และ BTC",
            "ForexFactory High-Impact Alert: US CPI Inflation and FOMC Rate Decision Ahead",
            "Markets brace for volatility across Gold XAUUSD and Bitcoin ahead of key Federal Reserve FOMC and CPI releases.",
            "ForexFactory",
            "FOREXFACTORY",
            FOREXFACTORY_CALENDAR_WEB_URL,
            25 * 60,
        ),
        (
            "ราคาทองคำสปอต (XAUUSD) ยืนใกล้ระดับสูงสุดเป็นประวัติการณ์ รับแรงซื้อสินทรัพย์ปลอดภัยและธนาคารกลาง",
            "ทองคำยังคงได้รับแรงหนุนแข็งแกร่ง หลังธนาคารกลางทั่วโลกเดินหน้าสะสมทองคำสำรองต่อเนื่อง ท่ามกลางความตึงเครียดทางภูมิรัฐศาสตร์",
            "Gold Spot Holds Near Record High on Safe-Haven Demand and Central Bank Buying",
            "XAUUSD remains well supported as global central banks expand bullion reserves amid persistent geopolitical tensions.",
            "Reuters Markets",
            "XAUUSD",
            "https://www.reuters.com/markets/commodities/",
            42 * 60,
        ),
        (
            "เจ้าหน้าที่เฟดส่งสัญญาณระมัดระวังแนวทางลดอัตราดอกเบี้ย ก่อนการประชุม FOMC",
            "กรรมการ FOMC ย้ำการตัดสินใจขึ้นอยู่กับข้อมูลเศรษฐกิจ โดยตลาดกำลังชั่งน้ำหนักระหว่างเงินเฟ้อที่เริ่มชะลอตัวกับตลาดแรงงานที่ยังแข็งแกร่ง",
            "Federal Reserve Officials Signal Cautious Path on Interest Rate Cuts Ahead of FOMC",
            "FOMC policymakers emphasize data dependence as markets weigh cooling inflation against resilient labor readings.",
            "Bloomberg Macro",
            "MACRO",
            "https://www.bloomberg.com/markets",
            75 * 60,
        ),
        (
            "บิทคอยน์เผชิญแรงขายทำกำไรระยะสั้น หลังเกิดการล้างพอร์ตฝั่ง Long บริเวณแนวต้านสำคัญ",
            "มูลค่าสัญญาคงค้าง (Open Interest) ของฟิวเจอร์ส BTC ลดความร้อนแรงลง หลังเกิดแรงเหวี่ยงระหว่างวันจนสถานะเลเวอเรจสูงถูกบังคับปิด",
            "Bitcoin Faces Short-Term Selling Pressure After Leverage Liquidations Near Key Resistance",
            "BTC futures open interest cooled as over-leveraged long positions saw liquidations following intraday volatility.",
            "Cointelegraph",
            "BTC",
            "https://cointelegraph.com/",
            110 * 60,
        ),
        (
            "XAUUSD ย่อตัวเล็กน้อย หลังดอลลาร์สหรัฐฯ และบอนด์ยีลด์ดีดขึ้นก่อนประกาศตัวเลข CPI",
            "แรงแข็งค่าของดอลลาร์สหรัฐฯ กดดันราคาทองคำสปอตระยะสั้น ขณะที่นักลงทุนชะลอการเปิดสถานะเพื่อรอตัวเลขเงินเฟ้อ CPI",
            "XAUUSD Retreats Slightly as US Dollar and Treasury Yields Climb Ahead of CPI Report",
            "Stronger dollar momentum weighed modestly on spot gold prices as traders awaited headline CPI inflation data.",
            "MarketWatch",
            "XAUUSD",
            "https://www.marketwatch.com/",
            155 * 60,
        ),
        (
            "[ForexFactory] แรงงานสหรัฐฯ (NFP) และ Core PCE ชี้ชะตาทิศทางดอลลาร์ ทองคำ และบิทคอยน์",
            "นักเทรด ForexFactory ประเมินหากตัวเลขการจ้างงานนอกภาคเกษตรชะลอตัวกว่าคาด จะเปิดทางเฟดลดดอกเบี้ยและหนุน XAUUSD กับ BTC ปรับตัวขึ้น",
            "ForexFactory Focus: US Non-Farm Payrolls and Core PCE to Drive Gold and Bitcoin Rally",
            "Softer labor payrolls and cooling PCE inflation strengthen dovish Fed rate cut expectations, boosting XAUUSD and BTC.",
            "ForexFactory",
            "FOREXFACTORY",
            FOREXFACTORY_CALENDAR_WEB_URL,
            185 * 60,
        ),
        (
            "เงินเฟ้อ CPI สหรัฐฯ ชะลอตัวลงเล็กน้อย หนุนแรงซื้อสินทรัพย์เสี่ยงทั้ง Bitcoin และทองคำ",
            "ตัวเลขเงินเฟ้อพื้นฐานที่อ่อนลงกว่าคาดตอกย้ำความคาดหวังเฟดผ่อนคลายนโยบายการเงิน ช่วยหนุนทั้ง BTC และ XAUUSD ดีดตัวขึ้น",
            "US CPI Inflation Cools Slightly, Boosting Risk Appetite Across Bitcoin and Gold",
            "Softer core consumer price figures reinforced dovish Fed rate cut expectations, supporting BTC and XAUUSD rallies.",
            "CNBC Markets",
            "MACRO",
            "https://www.cnbc.com/markets/",
            210 * 60,
        ),
        (
            "ก.ล.ต. สหรัฐฯ (SEC) ทบทวนกรอบโครงสร้างตลาดคริปโตใหม่ ขณะที่คองเกรสถกร่างกฎหมายกำกับดูแล",
            "หน่วยงานกำกับดูแลและฝ่ายนิติบัญญัติเดินหน้าหารือมาตรฐานการปฏิบัติตามกฎระเบียบและการรับฝากสินทรัพย์ดิจิทัลสำหรับสถาบัน",
            "SEC Reviews New Crypto Market Structure Framework as Congress Debates Regulation",
            "Lawmakers and regulators continue discussions on digital asset compliance standards and institutional custody rules.",
            "CoinDesk",
            "BTC",
            "https://www.coindesk.com/",
            280 * 60,
        ),
        (
            "ความตึงเครียดภูมิรัฐศาสตร์ตะวันออกกลางหนุนความผันผวนทองคำแท่งอยู่ระดับสูง",
            "กระแสเงินทุนไหลเข้ากองทุนทองคำ ETF และทองคำแท่งเพิ่มขึ้น ท่ามกลางความเสี่ยงความขัดแย้งที่กระตุ้นการถือครองสินทรัพย์ปลอดภัย",
            "Middle East Geopolitical Tensions Keep Gold Bullion Volatility Elevated",
            "Safe-haven flows into gold ETFs and physical bullion increased as conflict risks prompted defensive positioning.",
            "Financial Times",
            "XAUUSD",
            "https://www.ft.com/commodities",
            340 * 60,
        ),
        (
            "บิทคอยน์แกว่งตัวสะสมพลังในกรอบแคบ นักเทรดรอปัจจัยมหภาคใหม่นำทิศทาง",
            "ปริมาณการซื้อขายฝั่งสปอตทรงตัวบนกระดานเทรดหลัก โดยราคา BTC ยังประคองตัวเหนือแนวรับเส้นค่าเฉลี่ยเคลื่อนที่สำคัญได้",
            "Bitcoin Consolidates in Narrow Range as Traders Await Macro Catalysts",
            "Spot volumes steadied across major venues with BTC holding above moving average support levels.",
            "The Block",
            "BTC",
            "https://www.theblock.co/",
            420 * 60,
        ),
        (
            "ความเสี่ยงกำแพงภาษีการค้าโลกและเงินเฟ้อหนืด กดดันแนวโน้มการลดดอกเบี้ยของธนาคารกลาง",
            "นักเศรษฐศาสตร์เตือนมาตรการภาษีการค้าอาจทำให้การผ่อนคลายนโยบายการเงินล่าช้าลง และดึงอัตราผลตอบแทนพันธบัตรให้อยู่ในระดับสูง",
            "Global Tariff Risks and Sticky Inflation Complicate Central Bank Easing Outlook",
            "Economists warn trade war tariffs could delay monetary policy easing and keep Treasury yields elevated.",
            "WSJ Markets",
            "MACRO",
            "https://www.wsj.com/economy",
            510 * 60,
        ),
    ]

    items: list[dict[str, Any]] = []
    for title_th, summary_th, title_en, summary_en, source, default_asset, url, age_sec in curated:
        ts = now_ts - age_sec
        iso = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        sentiment, sentiment_score = classify_sentiment(title_en, summary_en)
        asset_tags, impact_tags = extract_tags(title_en, summary_en, default_asset=default_asset)
        items.append(
            {
                "id": _make_item_id(url + title_en, title_en),
                "title": title_th,
                "title_en": title_en,
                "url": url,
                "source": source,
                "published_at": iso,
                "published_ts": ts,
                "asset_tags": asset_tags,
                "sentiment": sentiment,
                "sentiment_score": sentiment_score,
                "impact_tags": impact_tags,
                "summary": summary_th,
                "is_translated": True,
            }
        )
    return items


def _compute_sentiment_summary(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate sentiment statistics for ALL, BTC, XAUUSD, MACRO, and FOREXFACTORY."""
    buckets: dict[str, list[dict[str, Any]]] = {
        "ALL": items,
        "BTC": [it for it in items if "BTC" in it.get("asset_tags", [])],
        "XAUUSD": [it for it in items if "XAUUSD" in it.get("asset_tags", [])],
        "MACRO": [it for it in items if "MACRO" in it.get("asset_tags", [])],
        "FOREXFACTORY": [it for it in items if "FOREXFACTORY" in it.get("asset_tags", [])],
    }

    summary: dict[str, dict[str, Any]] = {}
    for key, subset in buckets.items():
        total = len(subset)
        bullish = sum(1 for it in subset if it.get("sentiment") == "Bullish")
        bearish = sum(1 for it in subset if it.get("sentiment") == "Bearish")
        neutral = total - bullish - bearish

        if total == 0:
            score = 0.0
            label = "Neutral"
        else:
            avg_raw = sum(float(it.get("sentiment_score", 0.0)) for it in subset) / total
            score = round(max(-100.0, min(100.0, avg_raw * 100.0)), 1)
            if score >= 15.0:
                label = "Bullish"
            elif score <= -15.0:
                label = "Bearish"
            else:
                label = "Neutral"

        summary[key] = {
            "score": score,
            "label": label,
            "bullish": bullish,
            "bearish": bearish,
            "neutral": neutral,
            "total": total,
        }

    return summary


def _fetch_all_news(force_refresh: bool = False) -> tuple[list[dict[str, Any]], bool, str]:
    now = time.monotonic()
    if not force_refresh:
        with _NEWS_CACHE_LOCK:
            if _NEWS_CACHE["items"] is not None and now < _NEWS_CACHE["expires_at"]:
                return (
                    list(_NEWS_CACHE["items"]),
                    bool(_NEWS_CACHE["is_fallback"]),
                    str(_NEWS_CACHE["updated_at"]),
                )

    collected: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(RSS_FEEDS)))) as executor:
        futures = {executor.submit(_fetch_single_feed, feed): feed for feed in RSS_FEEDS}
        for future in as_completed(futures):
            feed = futures[future]
            try:
                feed_items = future.result()
                collected.extend(feed_items)
            except Exception as exc:
                logger.debug("RSS feed %s failed: %s", feed["name"], exc)

    if collected:
        deduped = deduplicate_news_items(collected)[:40]
        deduped = _localize_news_items_to_thai(deduped, use_network=True)
        is_fallback = False
    else:
        deduped = _build_fallback_news()
        is_fallback = True

    updated_at = _utc_now_iso()
    with _NEWS_CACHE_LOCK:
        _NEWS_CACHE["items"] = list(deduped)
        _NEWS_CACHE["is_fallback"] = is_fallback
        _NEWS_CACHE["updated_at"] = updated_at
        _NEWS_CACHE["expires_at"] = time.monotonic() + TTL_NEWS

    return deduped, is_fallback, updated_at


def get_news(
    asset: str = "ALL",
    sentiment: str = "ALL",
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Fetch, analyze, localize to Thai, integrate today's ForexFactory numeric evaluations,
    cache, and filter BTC / XAUUSD / Macro / ForexFactory news."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        news_fut = pool.submit(_fetch_all_news, force_refresh)
        cal_fut = pool.submit(_fetch_forexfactory_calendar, force_refresh)
        rss_items, is_fallback, updated_at = news_fut.result()
        calendar_events, calendar_is_fallback, _ = cal_fut.result()

    # Evaluate and inject today's ForexFactory economic numbers directly into the Sentiment Hub
    today_ff_items = build_today_ff_news_items(calendar_events)
    today_ff_summary = compute_today_ff_summary(calendar_events)
    all_items = today_ff_items + list(rss_items)

    sentiment_summary = _compute_sentiment_summary(all_items)

    asset_filter = (asset or "ALL").strip().upper()
    sentiment_filter = (sentiment or "ALL").strip().upper()

    filtered = all_items
    if asset_filter != "ALL":
        filtered = [it for it in filtered if asset_filter in it.get("asset_tags", [])]
    if sentiment_filter != "ALL":
        filtered = [
            it for it in filtered if str(it.get("sentiment", "")).upper() == sentiment_filter
        ]

    high_impact_count = sum(1 for ev in calendar_events if ev.get("impact") == "High")

    return {
        "items": filtered,
        "sentiment_summary": sentiment_summary,
        "economic_calendar": calendar_events,
        "today_ff_summary": today_ff_summary,
        "high_impact_count": high_impact_count,
        "calendar_is_fallback": calendar_is_fallback,
        "is_fallback": is_fallback,
        "updated_at": updated_at,
    }
