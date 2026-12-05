#!/usr/bin/env python3
"""Grade LiveCodeBench generations against public and private tests.

Run this inside a container with no network (see grade.sh): it executes
model-written code. Grading is stop-only, so a response cut off by the token
limit fails. The code is the last fenced block of the final answer. Each
test runs in a fresh process with a 6 s limit, and a problem stops at its
first failing test. Output comparison follows LiveCodeBench: stripped lines
must match, or every whitespace-separated token must be the same number.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import os
import pickle
import re
import resource
import subprocess
import tempfile
import zlib
from decimal import Decimal, InvalidOperation
from pathlib import Path

TEST_TIMEOUT_S = 6
IMPORTS = """from string import *
from re import *
from datetime import *
from collections import *
from heapq import *
from bisect import *
from copy import *
from math import *
from random import *
from statistics import *
from itertools import *
from functools import *
from operator import *
from io import *
from sys import *
from json import *
from builtins import *
from typing import *
import string, re, datetime, collections, heapq, bisect, copy, math, random, statistics, itertools, functools, operator, io, sys, json
sys.setrecursionlimit(50000)
"""
FUNCTIONAL_DRIVER = """
import json as _json, sys as _sys
_args = [_json.loads(_line) for _line in open(_sys.argv[1]).read().split("\\n") if _line.strip()]
_result = getattr(Solution(), {func!r})(*_args)
print(_json.dumps(_result))
"""
CODE_BLOCK = re.compile(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", re.DOTALL)


class _StringsOnly(pickle.Unpickler):
    """The private tests are a pickled JSON string. Refuse any class lookup."""

    def find_class(self, module: str, name: str):
        raise pickle.UnpicklingError(f"refusing global {module}.{name}")


def load_tests(problem: dict) -> list[dict]:
    tests = json.loads(problem["public_test_cases"])
    private = problem["private_test_cases"]
    try:
        tests += json.loads(private)
    except json.JSONDecodeError:
        raw = zlib.decompress(base64.b64decode(private.encode("utf-8")))
        tests += json.loads(_StringsOnly(io.BytesIO(raw)).load())
    return tests


def extract_code(content: str) -> str | None:
    blocks = CODE_BLOCK.findall(content)
    return blocks[-1] if blocks else None


def limit_memory() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))


def same_output(actual: str, expected: str) -> bool:
    got = [line.strip() for line in actual.strip().split("\n")]
    want = [line.strip() for line in expected.strip().split("\n")]
    if got == want:
        return True
    if len(got) != len(want):
        return False
    for got_line, want_line in zip(got, want, strict=True):
        if got_line == want_line:
            continue
        got_tokens, want_tokens = got_line.split(), want_line.split()
        if len(got_tokens) != len(want_tokens):
            return False
        try:
            if any(Decimal(a) != Decimal(b) for a, b in zip(got_tokens, want_tokens, strict=True)):
                return False
        except InvalidOperation:
            return False
    return True


def run_python(path: str, stdin: str | None, argv: list[str]) -> tuple[str, str | None]:
    try:
        proc = subprocess.run(
            ["python3", path, *argv],
            check=False,
            input=stdin,
            capture_output=True,
            text=True,
            timeout=TEST_TIMEOUT_S,
            preexec_fn=limit_memory,
        )
    except subprocess.TimeoutExpired:
        return "", "timeout"
    if proc.returncode != 0:
        lines = proc.stderr.strip().splitlines()
        return proc.stdout, f"runtime_error: {lines[-1][:200]}" if lines else "runtime_error"
    return proc.stdout, None


def grade_one(row: dict, problem: dict) -> dict:
    result = {key: row[key] for key in ("question_id", "difficulty", "sample", "finish_reason", "completion_tokens")}
    if row["finish_reason"] != "stop":
        return {**result, "passed": False, "reason": f"finish_reason={row['finish_reason']}"}
    code = extract_code(row["content"])
    if code is None:
        return {**result, "passed": False, "reason": "no_code_block"}
    tests = load_tests(problem)
    func = json.loads(problem["metadata"] or "{}").get("func_name")
    with tempfile.TemporaryDirectory() as work:
        source = Path(work, "solution.py")
        if func:
            source.write_text(IMPORTS + code + FUNCTIONAL_DRIVER.format(func=func))
        else:
            source.write_text(IMPORTS + code)
        for number, test in enumerate(tests):
            if func:
                args_path = Path(work, "args.txt")
                args_path.write_text(test["input"])
                output, error = run_python(str(source), None, [str(args_path)])
                if error is None:
                    try:
                        ok = json.loads(output.strip().splitlines()[-1]) == json.loads(test["output"])
                    except (json.JSONDecodeError, IndexError):
                        ok = False
                else:
                    ok = False
            else:
                output, error = run_python(str(source), test["input"], [])
                ok = error is None and same_output(output, test["output"])
            if not ok:
                reason = error or "wrong_answer"
                return {**result, "passed": False, "reason": reason, "failed_test": number, "tests": len(tests)}
    return {**result, "passed": True, "reason": "ok", "tests": len(tests)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    problems = {}
    for line in args.dataset.read_text().splitlines():
        if line.strip():
            problem = json.loads(line)
            problems[problem["question_id"]] = problem
    rows = [json.loads(line) for line in args.generations.read_text().splitlines() if line.strip()]

    graded = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(grade_one, row, problems[row["question_id"]]) for row in rows]
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            graded.append(future.result())
            if done % 25 == 0:
                print(f"graded {done}/{len(rows)}", flush=True)
    graded.sort(key=lambda r: (r["question_id"], r["sample"]))
    args.output.write_text("".join(json.dumps(r) + "\n" for r in graded))

    passed = sum(r["passed"] for r in graded)
    print(json.dumps({"graded": len(graded), "passed": passed, "pass_rate": round(passed / len(graded), 4)}))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    raise SystemExit(main())
