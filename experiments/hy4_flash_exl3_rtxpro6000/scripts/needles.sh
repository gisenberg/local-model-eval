#!/usr/bin/env bash
E=$1; MODEL=$2
for t in ${TARGETS:-250000 500000 1000000}; do
  $(dirname "$0")/disk_sampler.sh $E/disk_needle_$t.tsv & SP=$!
  python3 tools/concurrent_needle_bench.py --base-url http://127.0.0.1:8097 --model $MODEL --sessions 1 --target-tokens $t --decode-tokens 512 --extra-body '{"chat_template_kwargs":{"reasoning_effort":"no_think"}}' --output $E/needle_$t.json > $E/needle_$t.log 2>&1
  echo "needle $t rc=$?"
  kill $SP
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
done
