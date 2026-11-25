#!/usr/bin/env python3
"""Import a Hugging Face news dataset into the news JSON lines (spec F14).

Supported: maryamfakhari/crypto-news-coindesk-2020-2025 (CC BY-NC 4.0,
noncommercial use): CoinDesk Data articles 2020-01 .. 2025-01 from 50+
outlets, with title, body, categories and publication time (UTC).

  curl -L -o data/coindesk-2020-2025.csv \\
    https://huggingface.co/datasets/maryamfakhari/crypto-news-coindesk-2020-2025/resolve/main/coindesk-crypto-news-2020-2025.csv
  python import_hf_news.py --csv data/coindesk-2020-2025.csv --from 2024-01-01 --to 2025-01-01 --out data/news-2024.jsonl

Duplicates (same title) are dropped. `--filter macro-sol` keeps only the
news that can move the market or concern Solana: a macro / regulation
keyword (SEC, Fed, rates, inflation, jobs, ETF, courts, Congress, election,
tariffs, dollar, economy...) or Solana (category SOL or the word), and drops
the sponsored content and the price predictions / price or technical
analyses (noise).
"""

import argparse
import csv
import datetime as dt
import html
import json
import os
import re
import sys

UTC = dt.timezone.utc

MACRO = (
    "sec ", "sec's", "sec.", "gensler", "federal reserve", "fed ", "fed's", "fomc", "powell",
    "interest rate", "rate cut", "rate hike", "inflation", "cpi", "pce", "jobs report",
    "nonfarm", "payroll", "unemployment", "treasury", "yields", "regulat", "lawsuit", "court",
    "judge", "etf", "congress", "senate", "white house", "election", "trump", "harris",
    "biden", "recession", "tariff", "dollar", "economy", "economic", "gdp", "stimulus",
    "ban ", "sanction", "hack", "exploit",
)
NOISE = (
    "price prediction", "price analysis", "technical analysis", "price forecast",
    "prediction:", "could reach", "will reach", "to buy now", "best crypto", "top 5", "top 10",
)


def relevant(title, body, categories):
    """Macro / regulation or Solana news, not sponsored, not a price call."""
    cats = set(categories.split("|"))
    t, text = title.lower(), (title + " " + body).lower()
    if "SPONSORED" in cats or any(k in t for k in NOISE):
        return False
    return "SOL" in cats or "solana" in text or any(k in text for k in MACRO)


def clean(text):
    """Text without HTML tags and entities, on one line of spaces."""
    text = html.unescape(re.sub(r"<[^>]+>", " ", text or ""))
    return re.sub(r"\s+", " ", text).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True)
    p.add_argument("--from", dest="start", required=True, help="YYYY-MM-DD (UTC)")
    p.add_argument("--to", dest="end", required=True, help="YYYY-MM-DD (UTC, excluded)")
    p.add_argument("--out", default="data/news.jsonl")
    p.add_argument("--filter", choices=["none", "macro-sol"], default="none")
    a = p.parse_args()
    start = dt.datetime.strptime(a.start, "%Y-%m-%d").replace(tzinfo=UTC)
    end = dt.datetime.strptime(a.end, "%Y-%m-%d").replace(tzinfo=UTC)

    csv.field_size_limit(10**9)
    news, titles = [], set()
    with open(a.csv, encoding="utf-8", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            try:
                when = dt.datetime.strptime(r["published_on"][:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
            except (KeyError, ValueError):
                continue
            if not (start <= when < end):
                continue
            title = clean(r.get("title"))
            if not title or title.lower() in titles:
                continue
            body = clean(r.get("body"))
            if a.filter == "macro-sol" and not relevant(title, body, r.get("categories", "")):
                continue
            titles.add(title.lower())
            news.append({
                "id": f"hf-{r.get('id', '')}",
                "time_ms": int(when.timestamp() * 1000),
                "source": "coindesk-hf",
                "domain": r.get("source", ""),
                "title": title,
                "body": body,
                "url": r.get("url", ""),
                "categories": r.get("categories", ""),
            })
    news.sort(key=lambda n: n["time_ms"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for n in news:
            f.write(json.dumps(n, ensure_ascii=False) + "\n")
    print(f"{len(news)} news from {a.start} to {a.end} in {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
