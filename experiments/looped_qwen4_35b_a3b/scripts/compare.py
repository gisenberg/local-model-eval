#!/usr/bin/env python3
"""Compare two graded LiveCodeBench arms problem by problem.

Each problem's score is its mean pass rate over samples. The difference
between arms gets a 95% bootstrap interval over problems, and an exact
sign test counts the problems where one arm scored higher. Both treat the
problem, not the sample, as the unit, because samples of one problem are
correlated.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import statistics
from pathlib import Path


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def per_problem(rows: list[dict]) -> dict[str, float]:
    scores: dict[str, list[int]] = collections.defaultdict(list)
    for row in rows:
        scores[row["question_id"]].append(int(row["passed"]))
    return {qid: statistics.mean(values) for qid, values in scores.items()}


def sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


def summary(rows: list[dict]) -> dict:
    by_difficulty = collections.defaultdict(list)
    for row in rows:
        by_difficulty[row["difficulty"]].append(row["passed"])
    tokens = [row["completion_tokens"] or 0 for row in rows]
    return {
        "samples": len(rows),
        "passed": sum(row["passed"] for row in rows),
        "pass_rate": round(statistics.mean(row["passed"] for row in rows), 4),
        "by_difficulty": {
            name: f"{sum(values)}/{len(values)} ({100 * statistics.mean(values):.1f}%)"
            for name, values in sorted(by_difficulty.items())
        },
        "cut_off": sum(row["finish_reason"] != "stop" for row in rows),
        "mean_completion_tokens": round(statistics.mean(tokens)),
        "failure_reasons": dict(collections.Counter(row["reason"].split(":")[0] for row in rows if not row["passed"])),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--bootstrap", type=int, default=20000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    base_rows, cand_rows = load(args.baseline), load(args.candidate)
    base, cand = per_problem(base_rows), per_problem(cand_rows)
    shared = sorted(set(base) & set(cand))
    diffs = [cand[qid] - base[qid] for qid in shared]
    rng = random.Random(0)
    boots = sorted(
        statistics.mean(rng.choice(diffs) for _ in diffs) for _ in range(args.bootstrap)
    )
    wins = sum(d > 0 for d in diffs)
    losses = sum(d < 0 for d in diffs)
    result = {
        "baseline": {"file": args.baseline.name, **summary(base_rows)},
        "candidate": {"file": args.candidate.name, **summary(cand_rows)},
        "paired": {
            "problems": len(shared),
            "mean_difference_pp": round(100 * statistics.mean(diffs), 2),
            "bootstrap_95ci_pp": [
                round(100 * boots[int(0.025 * len(boots))], 2),
                round(100 * boots[int(0.975 * len(boots))], 2),
            ],
            "problems_candidate_higher": wins,
            "problems_candidate_lower": losses,
            "problems_tied": len(shared) - wins - losses,
            "sign_test_p": round(sign_test(wins, losses), 4),
        },
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
