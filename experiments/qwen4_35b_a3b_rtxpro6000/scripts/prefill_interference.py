#!/usr/bin/env python3
"""Measure how a cold long prefill stalls another request's decode.

One request streams a long answer. A few seconds in, a second request sends a
cold prompt of --prefill-tokens. The script records the decoding stream's
token gaps before, during, and after that prefill, so a long stall shows up
as the largest gap.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import threading
import time
import urllib.request
from pathlib import Path


def post_stream(base_url: str, body: dict, on_token) -> None:
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(dict(body, stream=True)).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=3600) as response:
        for raw in response:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    on_token(time.perf_counter())


def filler(tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    # About 30 tokens per line, as in tools/concurrent_needle_bench.py.
    return "".join(
        f"Record {rng.randrange(10**6)}: {rng.randrange(400)} units moved on day {rng.randrange(365)}, "
        f"aisle {rng.randrange(90)}, checked by team {rng.randrange(40)}.\n"
        for _ in range(tokens // 30)
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8098")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--prefill-tokens", type=int, default=500_000)
    parser.add_argument("--decode-tokens", type=int, default=12_000)
    parser.add_argument("--delay-s", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=int(time.time()))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    off = {"chat_template_kwargs": {"reasoning_effort": "off"}}

    stamps: list[float] = []
    prefill = {}

    def decoder() -> None:
        post_stream(args.base_url, {
            "model": args.model,
            "messages": [{"role": "user", "content": "Write a very long, detailed history of computing, "
                          "chapter by chapter, from the abacus to modern GPUs. Do not stop early."}],
            "max_tokens": args.decode_tokens, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
            "ignore_eos": True, **off,
        }, stamps.append)

    def prefiller() -> None:
        time.sleep(args.delay_s)
        prompt = filler(args.prefill_tokens, args.seed) + "\nHow many lines mention aisle 7? Answer with a guess."
        prefill["sent"] = time.perf_counter()
        first: list[float] = []
        post_stream(args.base_url, {
            "model": args.model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 16, "temperature": 0, **off,
        }, lambda t: first.append(t))
        prefill["first_token"] = first[0] if first else time.perf_counter()

    threads = [threading.Thread(target=decoder), threading.Thread(target=prefiller)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    start, end = prefill["sent"], prefill["first_token"]

    def rate(lo: float, hi: float) -> float | None:
        count = sum(lo <= t < hi for t in stamps)
        return round(count / (hi - lo), 1) if hi > lo else None

    gaps = [b - a for a, b in itertools.pairwise(stamps)]
    during = [b - a for a, b in itertools.pairwise(stamps) if start <= b <= end]
    result = {
        "prefill_tokens": args.prefill_tokens,
        "prefill_ttft_s": round(end - start, 2),
        "decode_events_per_s_before": rate(stamps[0], start),
        "decode_events_per_s_during_prefill": rate(start, end),
        "decode_events_per_s_after": rate(end, stamps[-1]),
        "max_gap_during_prefill_s": round(max(during), 3) if during else None,
        "max_gap_overall_s": round(max(gaps), 3) if gaps else None,
        "decode_events": len(stamps),
    }
    print(json.dumps(result), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
