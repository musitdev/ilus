# tools/news: news history and Laya scores (spec F14)

Python tools that prepare the news for the simulations:

1. `fetch_news.py`: past crypto news with their publication time, to JSON lines.
   - `--source coindesk` (default choice once a key is set): CoinDesk Data API, free
     key in `~/.config/ilus/coindesk.key` (or `COINDESK_API_KEY`); title + body,
     filtered by category (`--categories SOL`).
   - `--source gdelt`: GDELT, no key, titles only, noisy, rate-limited (one request
     every 5 s).
   - Resumable: written after each window; windows done are skipped on the next run.
   - `import_hf_news.py`: the Hugging Face dataset
     `maryamfakhari/crypto-news-coindesk-2020-2025` (CoinDesk Data, 2020-01 .. 2025-01,
     CC BY-NC 4.0: noncommercial use); `--filter macro-sol` keeps the news with a
     macro / regulation keyword or about Solana, without sponsored content and price
     predictions (2024: 48,666 of 123,282).
2. `score_news.py`: each news item scored by [Laya](https://huggingface.co/convaiinnovations/laya)
   (local, CPU) with the typed questions of `questions.json`: about Solana (probability),
   direction (bullish / bearish / neutral with probabilities), magnitude (0 – 2),
   confidence. Output: a CSV, resumable.

```sh
cd tools/news
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python fetch_news.py --source coindesk --from 2025-11-01 --to 2026-11-01 --out data/news.jsonl
python score_news.py --news data/news.jsonl --out data/scores.csv

# 2024 from the Hugging Face dataset (CPU: about 1 news per second, 12 h)
curl -L -o data/coindesk-2020-2025.csv https://huggingface.co/datasets/maryamfakhari/crypto-news-coindesk-2020-2025/resolve/main/coindesk-crypto-news-2020-2025.csv
python import_hf_news.py --csv data/coindesk-2020-2025.csv --from 2024-01-01 --to 2025-01-01 --filter macro-sol --out data/news-2024.jsonl
nohup python score_news.py --news data/news-2024.jsonl --out data/scores-2024.csv > data/score-2024.log 2>&1 &
```

Licence: the Laya weights and the `laya` package are Apache 2.0; its continuous
learning package (`vegaml-learn`) is for noncommercial use only.
