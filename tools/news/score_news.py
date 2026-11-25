#!/usr/bin/env python3
"""Score past news with Laya (spec F14): one line of predictions per news item.

Input: the JSON lines of fetch_news.py. Questions: questions.json (typed Laya
questions, editable). Output CSV, one line per news item, sorted by time:
  time_ms, id, source, domain, title,
  market_moving           probability that it can move the whole crypto market,
  about_solana            probability that it concerns Solana,
  direction               bullish / bearish / neutral (the most probable),
  p_bullish, p_bearish, p_neutral,
  magnitude               expected level, 0 negligible .. 2 strong,
  direction_confidence    Laya's confidence in the direction
Resumable: news already in the output are not scored again.

  python score_news.py --news data/news.jsonl --out data/scores.csv
"""

import argparse
import csv
import json
import os
import sys
import time

FIELDS = [
    "time_ms", "id", "source", "domain", "title", "market_moving", "about_solana", "direction",
    "p_bullish", "p_bearish", "p_neutral", "magnitude", "direction_confidence",
]


def state(n, max_body):
    """The text Laya reads: the title, then the beginning of the body."""
    body = (n.get("body") or "")[:max_body]
    return n["title"] + (("\n\n" + body) if body else "")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--news", default="data/news.jsonl")
    p.add_argument("--out", default="data/scores.csv")
    p.add_argument("--questions", default=os.path.join(os.path.dirname(__file__), "questions.json"))
    p.add_argument("--max-body", type=int, default=300, help="characters of the body read")
    p.add_argument("--threads", type=int, default=16, help="CPU threads (physical cores)")
    p.add_argument("--limit", type=int, default=0, help="score at most N news (0: all)")
    a = p.parse_args()

    with open(a.questions, encoding="utf-8") as f:
        questions = json.load(f)
    with open(a.news, encoding="utf-8") as f:
        news = [json.loads(l) for l in f if l.strip()]

    rows = {}
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8", newline="") as f:
            rows = {r["id"]: r for r in csv.DictReader(f)}
    todo = [n for n in news if n["id"] not in rows]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(news)} news, {len(rows)} already scored, {len(todo)} to score", file=sys.stderr)

    import torch

    torch.set_num_threads(a.threads)
    from laya import Router  # loaded only when there is work

    router = Router()
    t0 = time.time()

    def save():
        tmp = a.out + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in sorted(rows.values(), key=lambda r: int(r["time_ms"])):
                w.writerow(r)
        os.replace(tmp, a.out)

    for i, n in enumerate(todo, 1):
        ans = router.predict(state(n, a.max_body), questions)["answers"]
        d = ans["direction"]
        rows[n["id"]] = {
            "time_ms": n["time_ms"],
            "id": n["id"],
            "source": n["source"],
            "domain": n.get("domain", ""),
            "title": n["title"],
            "market_moving": round(ans["market_moving"]["noul"], 4),
            "about_solana": round(ans["about_solana"]["noul"], 4),
            "direction": d["choice"],
            "p_bullish": round(d["probabilities"]["bullish"], 4),
            "p_bearish": round(d["probabilities"]["bearish"], 4),
            "p_neutral": round(d["probabilities"]["neutral"], 4),
            "magnitude": round(ans["magnitude"]["score"], 4),
            "direction_confidence": round(d["answer_confidence"], 4),
        }
        if i % 200 == 0:
            save()
            rate = i / (time.time() - t0)
            left = (len(todo) - i) / rate / 3600
            print(f"  {i}/{len(todo)} ({rate:.2f} news/s, {left:.1f} h left)", file=sys.stderr, flush=True)
    save()
    print(f"{len(rows)} scores in {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
