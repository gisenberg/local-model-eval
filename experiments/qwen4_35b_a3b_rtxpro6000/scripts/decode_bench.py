#!/usr/bin/env python3
"""Measure streaming decode speed at several concurrency levels.

Each wave sends N requests at once, each with a different coding prompt, so
speculative acceptance reflects varied real text rather than one repeated
prompt. Per-request decode speed is measured from the first streamed token,
and the aggregate divides all completion tokens by the wave's wall time.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

PROMPTS = (
    "Write a Python LRU cache class with O(1) get and put, with type hints and docstrings.",
    "Explain how a B-tree insert splits nodes, then implement insert in Rust.",
    "Write a TypeScript debounce and throttle utility with tests in Vitest.",
    "Implement Dijkstra's algorithm in Go with a binary heap and explain its complexity.",
    "Write a bash script that rotates log files older than 7 days and compresses them.",
    "Design a SQL schema for a library system with loans and holds, with example queries.",
    "Implement a tokenizer and recursive-descent parser for arithmetic in Python.",
    "Write a React hook that syncs state to localStorage with SSR safety.",
    "Explain the CAP theorem with concrete examples, then sketch a quorum read in Python.",
    "Write a C function that parses an IPv4 address string safely, with tests.",
    "Implement a thread-safe bounded queue in Java with conditions, and explain it.",
    "Write a Python asyncio web crawler with a concurrency limit and retries.",
    "Implement merge sort and quicksort in Haskell and compare their behavior.",
    "Write a Dockerfile and compose file for a Flask app with Postgres and Redis.",
    "Explain how TCP congestion control works, then simulate AIMD in Python.",
    "Write a Rust CLI that counts words in files in parallel with rayon.",
)


def stream(base_url: str, model: str, prompt: str, max_tokens: int, extra: dict[str, Any]) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        **extra,
    }
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    sent = time.perf_counter()
    first = None
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(request, timeout=1800) as response:
        for raw in response:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if first is None and (delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")):
                    first = time.perf_counter()
    ended = time.perf_counter()
    tokens = usage.get("completion_tokens") or 0
    window = ended - (first or ended)
    return {
        "ttft_s": round((first or ended) - sent, 3),
        "elapsed_s": round(ended - sent, 3),
        "completion_tokens": tokens,
        "decode_tok_s": round((tokens - 1) / window, 2) if window > 0 and tokens > 1 else None,
    }


def wave(base_url: str, model: str, concurrency: int, max_tokens: int, extra: dict[str, Any], offset: int) -> dict[str, Any]:
    barrier = threading.Barrier(concurrency)

    def job(index: int) -> dict[str, Any]:
        barrier.wait()
        return stream(base_url, model, PROMPTS[(offset + index) % len(PROMPTS)], max_tokens, extra)

    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(job, range(concurrency)))
    elapsed = time.perf_counter() - started
    decode = [r["decode_tok_s"] for r in results if r["decode_tok_s"]]
    total = sum(r["completion_tokens"] for r in results)
    return {
        "concurrency": concurrency,
        "aggregate_tok_s": round(total / elapsed, 1),
        "per_request_decode_median": round(statistics.median(decode), 1) if decode else None,
        "per_request_decode_min": round(min(decode), 1) if decode else None,
        "ttft_median_s": round(statistics.median(r["ttft_s"] for r in results), 3),
        "completion_tokens": total,
        "elapsed_s": round(elapsed, 2),
        "requests": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8098/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--concurrency", default="1,2,4,8")
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--extra-body",
        default='{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "chat_template_kwargs": {"reasoning_effort": "high"}}',
        help="JSON merged into every request. The default is the model card's thinking-mode sampling.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extra = json.loads(args.extra_body)
    base_url = args.base_url.rstrip("/")

    wave(base_url, args.model, 1, 64, extra, 0)  # warmup
    waves = []
    offset = 0
    for concurrency in (int(value) for value in args.concurrency.split(",")):
        for trial in range(args.trials):
            result = wave(base_url, args.model, concurrency, args.max_tokens, extra, offset)
            offset += concurrency
            result["trial"] = trial + 1
            waves.append(result)
            summary = {k: v for k, v in result.items() if k != "requests"}
            print(json.dumps(summary), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"base_url": base_url, "model": args.model, "extra_body": extra,
                                       "max_tokens": args.max_tokens, "waves": waves}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
