# tools/news: news history and Laya scores (spec F14)

Python tools that prepare the news for the simulations:

1. `fetch_news.py`: past crypto news with their publication time, to JSON lines.
   - `--source coindesk` (default choice once a key is set): CoinDesk Data API, free
     key in `~/.config/ilus/coindesk.key` (or `COINDESK_API_KEY`); title + body,
     filtered by category (`--categories SOL`).
   - `--source gdelt`: GDELT, no key, titles only, noisy, rate-limited (one request
     every 5 s).
   - Resumable: written after each window; windows done are skipped on the next run.
2. `score_news.py`: each news item scored by [Laya](https://huggingface.co/convaiinnovations/laya)
   (local, CPU) with the typed questions of `questions.json`: about Solana (probability),
   direction (bullish / bearish / neutral with probabilities), magnitude (0 – 2),
   confidence. Output: a CSV, resumable.

```sh
cd tools/news
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python fetch_news.py --source coindesk --from 2025-11-01 --to 2026-11-01 --out data/news.jsonl
python score_news.py --news data/news.jsonl --out data/scores.csv
```

Licence: the Laya weights and the `laya` package are Apache 2.0; its continuous
learning package (`vegaml-learn`) is for noncommercial use only.
