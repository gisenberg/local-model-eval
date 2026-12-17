"""Run concurrent_needle_bench.py with shifted filler seeds, so runs share no prefix.

usage: needle_seeded.py <seed offset> <concurrent_needle_bench.py arguments>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import concurrent_needle_bench as bench

offset = int(sys.argv.pop(1))
original = bench.filler_lines
bench.filler_lines = lambda seed, count: original(seed + offset, count)
sys.exit(bench.main())
