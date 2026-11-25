#!/usr/bin/env python3
"""Fetch past crypto news with their publication time (spec F14).

Sources:
  gdelt     GDELT DOC API: no key; titles only; dated to the minute; noisy.
  coindesk  CoinDesk Data API (formerly CryptoCompare): needs a free key in
            ~/.config/ilus/coindesk.key (or COINDESK_API_KEY); title + body;
            crypto only; filtered by category (e.g. SOL).

Output: JSON lines (one news item per line), sorted by time, deduplicated:
  {"id", "time_ms", "source", "domain", "title", "body", "url"}
Resumable: the file is written after each request window; the windows
already fetched are listed in OUT.windows and skipped on the next run; the
windows that failed (rate limits, errors) are listed at the end: run again.

  python fetch_news.py --source gdelt --from 2025-11-01 --to 2026-11-01 --out data/news.jsonl
  python fetch_news.py --source coindesk --categories SOL --from 2025-11-01 --to 2026-11-01 --out data/news.jsonl
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request

UTC = dt.timezone.utc
GDELT_QUERY = '(solana OR "SOL token" OR "Solana ETF") sourcelang:english'


def get_json(url, headers=None, retries=5, pause=30.0):
    """GET a JSON document, retrying on errors and rate limits (longer and
    longer pauses); None if every try failed."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ilus-news/0.1", **(headers or {})})
            with urllib.request.urlopen(req, timeout=60) as r:
                text = r.read().decode("utf-8", "replace")
            return json.loads(text) if text.strip().startswith(("{", "[")) else None
        except Exception as e:  # network errors, 429, bad JSON
            print(f"  retry {attempt + 1}/{retries}: {e}", file=sys.stderr)
            time.sleep(pause * (attempt + 1))
    return None


def news_id(source, url, title):
    return hashlib.sha1(f"{source}|{url}|{title}".encode()).hexdigest()[:16]


def windows(start, end, hours):
    """Request windows [t, u) from start to end."""
    t = start
    while t < end:
        u = min(t + dt.timedelta(hours=hours), end)
        yield t, u
        t = u


def gdelt_window(t, u, query):
    """GDELT articles of one window (max 250), or None if the request failed."""
    params = {
        "query": query,
        "mode": "artlist",
        "format": "json",
        "maxrecords": "250",
        "sort": "datedesc",
        "startdatetime": t.strftime("%Y%m%d%H%M%S"),
        "enddatetime": u.strftime("%Y%m%d%H%M%S"),
    }
    d = get_json("https://api.gdeltproject.org/api/v2/doc/doc?" + urllib.parse.urlencode(params))
    if d is None:
        return None
    arts = d.get("articles", [])
    if len(arts) >= 250:
        print(f"  {t:%Y-%m-%d %H:%M}: 250 articles (window full: use a smaller --window-hours)", file=sys.stderr)
    out = []
    for a in arts:
        when = dt.datetime.strptime(a["seendate"], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
        out.append({
            "id": news_id("gdelt", a.get("url", ""), a.get("title", "")),
            "time_ms": int(when.timestamp() * 1000),
            "source": "gdelt",
            "domain": a.get("domain", ""),
            "title": a.get("title", "").strip(),
            "body": "",
            "url": a.get("url", ""),
        })
    return out


def coindesk(start, end, categories):
    """CoinDesk articles from end back to start (pages of 100)."""
    key = os.environ.get("COINDESK_API_KEY")
    key_file = os.path.expanduser("~/.config/ilus/coindesk.key")
    if not key and os.path.exists(key_file):
        with open(key_file, encoding="utf-8") as f:
            key = f.read().strip()
    if not key:
        sys.exit("coindesk: put the key in ~/.config/ilus/coindesk.key or COINDESK_API_KEY "
                 "(free key on developers.coindesk.com)")
    to_ts = int(end.timestamp())
    while to_ts > start.timestamp():
        params = {"lang": "EN", "limit": "100", "to_ts": str(to_ts)}
        if categories:
            params["categories"] = categories
        d = get_json(
            "https://data-api.coindesk.com/news/v1/article/list?" + urllib.parse.urlencode(params),
            headers={"authorization": f"Apikey {key}"},
        )
        arts = (d or {}).get("Data") or []
        if not arts:
            break
        for a in arts:
            ts = int(a.get("PUBLISHED_ON", 0))
            if ts < start.timestamp():
                continue
            yield {
                "id": news_id("coindesk", a.get("URL", ""), a.get("TITLE", "")),
                "time_ms": ts * 1000,
                "source": "coindesk",
                "domain": (a.get("SOURCE_DATA") or {}).get("NAME", ""),
                "title": (a.get("TITLE") or "").strip(),
                "body": (a.get("BODY") or "").strip(),
                "url": a.get("URL", ""),
            }
        oldest = min(int(a.get("PUBLISHED_ON", to_ts)) for a in arts)
        print(f"{dt.datetime.fromtimestamp(oldest, UTC):%Y-%m-%d %H:%M}: {len(arts)} articles", file=sys.stderr)
        if oldest >= to_ts:
            break
        to_ts = oldest - 1
        time.sleep(1.0)


class Store:
    """The output file (JSON lines, sorted, deduplicated) and its done windows."""

    def __init__(self, path):
        self.path, self.done_path = path, path + ".windows"
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.news, self.titles = {}, set()
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.add(json.loads(line))
        self.done = set()
        if os.path.exists(self.done_path):
            with open(self.done_path, encoding="utf-8") as f:
                self.done = {l.strip() for l in f if l.strip()}
        self.loaded = len(self.news)

    def add(self, n):
        k = (n["source"], n["title"].lower())
        if n["title"] and n["id"] not in self.news and k not in self.titles:
            self.news[n["id"]] = n
            self.titles.add(k)

    def save(self, window=None):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for n in sorted(self.news.values(), key=lambda n: n["time_ms"]):
                f.write(json.dumps(n, ensure_ascii=False) + "\n")
        os.replace(tmp, self.path)
        if window:
            self.done.add(window)
            with open(self.done_path, "a", encoding="utf-8") as f:
                f.write(window + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["gdelt", "coindesk"], default="gdelt")
    p.add_argument("--from", dest="start", required=True, help="YYYY-MM-DD (UTC)")
    p.add_argument("--to", dest="end", required=True, help="YYYY-MM-DD (UTC, excluded)")
    p.add_argument("--out", default="data/news.jsonl")
    p.add_argument("--query", default=GDELT_QUERY, help="GDELT query")
    p.add_argument("--window-hours", type=int, default=24, help="GDELT request window")
    p.add_argument("--categories", default="SOL", help="CoinDesk categories ('' for all)")
    a = p.parse_args()
    start = dt.datetime.strptime(a.start, "%Y-%m-%d").replace(tzinfo=UTC)
    end = dt.datetime.strptime(a.end, "%Y-%m-%d").replace(tzinfo=UTC)

    store = Store(a.out)
    failed = []
    if a.source == "gdelt":
        for t, u in windows(start, end, a.window_hours):
            key = f"gdelt|{a.query}|{t:%Y%m%d%H%M}|{u:%Y%m%d%H%M}"
            if key in store.done:
                continue
            arts = gdelt_window(t, u, a.query)
            if arts is None:
                failed.append(f"{t:%Y-%m-%d %H:%M} -> {u:%Y-%m-%d %H:%M}")
                print(f"{t:%Y-%m-%d %H:%M}: FAILED (kept for the next run)", file=sys.stderr)
            else:
                for n in arts:
                    store.add(n)
                store.save(key)
                print(f"{t:%Y-%m-%d %H:%M} -> {u:%Y-%m-%d %H:%M}: {len(arts)} articles, {len(store.news)} in total", file=sys.stderr)
            time.sleep(6.0)  # GDELT: at most one request every 5 seconds
    else:
        for n in coindesk(start, end, a.categories):
            store.add(n)
        store.save()
    print(f"{len(store.news)} news in {a.out} ({len(store.news) - store.loaded} new)", file=sys.stderr)
    if failed:
        print(f"{len(failed)} window(s) failed, run again to fetch them:", file=sys.stderr)
        for w in failed:
            print(f"  {w}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
