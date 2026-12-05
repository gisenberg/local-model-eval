#!/usr/bin/env bash
# Grade one arm's generations in a throwaway container with no network,
# because grading runs model-written code.
# Usage: grade.sh results/<arm>_generations.jsonl results/<arm>_graded.jsonl
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATASET_DIR=${DATASET_DIR:-/home/gisenberg/models/datasets/livecodebench-0fe84c39}
GENERATIONS=$(realpath "$1")
OUTPUT=$(realpath -m "$2")
touch "$OUTPUT"

docker run --rm --network none --cpus 12 --memory 48g \
  --user "$(id -u):$(id -g)" \
  -v "$HERE/scripts:/scripts:ro" \
  -v "$DATASET_DIR:/data:ro" \
  -v "$GENERATIONS:/in/generations.jsonl:ro" \
  -v "$OUTPUT:/out/graded.jsonl" \
  python:3.11.9-slim-bookworm \
  python3 -I /scripts/lcb_grade.py \
  --dataset /data/test6.jsonl \
  --generations /in/generations.jsonl \
  --output /out/graded.jsonl
