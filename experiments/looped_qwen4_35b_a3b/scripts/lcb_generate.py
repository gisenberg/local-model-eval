#!/usr/bin/env python3
"""Generate LiveCodeBench solutions from an OpenAI-compatible server.

Each (problem, sample) pair gets a fixed seed, so two arms see the same
seeds and can be compared problem by problem. Results are appended to a
JSONL file as they finish, and a rerun skips pairs already in that file.
The prompt follows LiveCodeBench's generic code-generation template.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

SYSTEM = (
    "You are an expert Python programmer. You will be given a question (problem specification) "
    "and will generate a correct Python program that matches the specification and passes all tests."
)
FORMAT_STDIN = (
    "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test "
    "on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python "
    "program runs, it reads the inputs, runs the algorithm and writes output to STDOUT."
)
FORMAT_STARTER = (
    "You will use the following starter code to write the solution to the problem and enclose your code "
    "within delimiters."
)


def build_prompt(problem: dict) -> str:
    if problem["starter_code"]:
        fmt, code = FORMAT_STARTER, problem["starter_code"]
    else:
        fmt, code = FORMAT_STDIN, "# YOUR CODE HERE"
    return (
        f"### Question:\n{problem['question_content']}\n\n"
        f"### Format: {fmt}\n```python\n{code}\n```\n\n"
        "### Answer: (use the provided format with backticks)\n\n"
    )


def request(base_url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return json.loads(response.read())
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt == 4:
                raise
            print(f"retry {attempt + 1} after {error}", flush=True)
            time.sleep(10 * (attempt + 1))
    raise AssertionError("unreachable")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8099/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=28672)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--effort", default="high")
    parser.add_argument("--limit", type=int, default=0, help="Only the first N problems, for smoke tests.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    problems = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
    problems.sort(key=lambda p: p["question_id"])
    if args.limit:
        problems = problems[: args.limit]

    done = set()
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            row = json.loads(line)
            done.add((row["question_id"], row["sample"]))
    jobs = [
        (index, problem, sample)
        for index, problem in enumerate(problems)
        for sample in range(args.samples)
        if (problem["question_id"], sample) not in done
    ]
    print(f"{len(problems)} problems, {len(jobs)} generations to run", flush=True)

    lock = threading.Lock()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    tokens_total = 0
    finished = 0

    def run(job: tuple[int, dict, int]) -> None:
        nonlocal tokens_total, finished
        index, problem, sample = job
        body = {
            "model": args.model,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(problem)}],
            "max_tokens": args.max_tokens,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "seed": 1000 * index + sample,
            "chat_template_kwargs": {"reasoning_effort": args.effort},
        }
        sent = time.perf_counter()
        response = request(args.base_url, body, timeout=7200)
        choice = response["choices"][0]
        message = choice["message"]
        row = {
            "question_id": problem["question_id"],
            "difficulty": problem["difficulty"],
            "sample": sample,
            "seed": body["seed"],
            "finish_reason": choice.get("finish_reason"),
            "completion_tokens": response.get("usage", {}).get("completion_tokens"),
            "elapsed_s": round(time.perf_counter() - sent, 1),
            "content": message.get("content") or "",
            "reasoning_chars": len(message.get("reasoning_content") or message.get("reasoning") or ""),
        }
        with lock:
            with args.output.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            tokens_total += row["completion_tokens"] or 0
            finished += 1
            if finished % 10 == 0 or finished == len(jobs):
                rate = tokens_total / (time.perf_counter() - started)
                print(f"{finished}/{len(jobs)} done, {rate:.0f} tok/s aggregate", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for future in concurrent.futures.as_completed([pool.submit(run, job) for job in jobs]):
            future.result()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
