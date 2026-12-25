"""News headlines from free RSS feeds (Google News search by company name).

Headlines are only ever used as *input to the news agent*, which proposes testable claims.
Nothing in a headline is treated as a fact, and no number from a headline can reach the user:
proposed claims go through the same formalise → audit → test → verdict pipeline as any other.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
from urllib.parse import quote_plus

import pandas as pd
import requests

from backend.core.http import configure_tls
from backend.data_layer.sources.base import DataSourceError

log = logging.getLogger(__name__)
GOOGLE_NEWS = "https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
_TAGS = re.compile(r"<[^>]+>")


def parse_feed(xml_text: str, symbol: str, max_items: int = 40) -> pd.DataFrame:
    """Parse RSS XML into rows (symbol, published_at, headline, url, source)."""
    import feedparser

    feed = feedparser.parse(xml_text)
    rows = []
    for entry in feed.entries[:max_items]:
        published = entry.get("published_parsed") or entry.get("updated_parsed")
        if not published or not entry.get("link") or not entry.get("title"):
            continue
        source = ""
        if isinstance(entry.get("source"), dict):
            source = entry["source"].get("title", "")
        headline = _TAGS.sub("", entry["title"]).strip()
        # Google News appends " - Publisher" to titles.
        if source and headline.endswith(f" - {source}"):
            headline = headline[: -len(source) - 3]
        rows.append(
            {
                "symbol": symbol,
                "published_at": dt.datetime(*published[:6]).replace(tzinfo=dt.UTC),
                "headline": headline[:500],
                "url": entry["link"][:1024],
                "source": (source or "rss")[:128],
            }
        )
    return pd.DataFrame(rows, columns=["symbol", "published_at", "headline", "url", "source"])


def fetch_news(symbol: str, company_name: str | None = None, timeout: float = 20) -> pd.DataFrame:
    configure_tls()
    name = (company_name or symbol).replace("Ltd.", "").replace("Limited", "").strip()
    url = GOOGLE_NEWS.format(query=quote_plus(f'"{name}" share'))
    try:
        resp = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise DataSourceError(f"rss: {symbol}: {exc}") from exc
    df = parse_feed(resp.text, symbol)
    if df.empty:
        raise DataSourceError(f"rss: no headlines for {symbol}")
    return df
