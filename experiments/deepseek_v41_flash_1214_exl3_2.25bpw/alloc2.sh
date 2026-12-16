#!/bin/bash
# usage: alloc2.sh "<ctx> <split> <chunk>" ...
S=/tmp/claude-1000/s/854192988436/scratchpad
cd ~/git/gisenberg/local-model-eval || exit 1
X=$PWD/experiments/deepseek_v41_flash_1214_exl3_2.25bpw
MN=deepseek-v41-flash-1214-exl3-2.25bpw-17283547
export EXL3_MOE_CPU_PROMOTE_BUDGET=16
for v in "$@"; do
  read -r ctx split chunk <<<"$v"
  N=ctx$((ctx/1024))k_split${split}_chunk${chunk}
  mkdir -p "$X/$N"
  sed "s/^  max_seq_len: .*/  max_seq_len: $ctx/; s/^  cache_size: .*/  cache_size: $ctx/; s/cpu_moe_split_experts: .*/cpu_moe_split_experts: $split/; s/chunk_size: .*/chunk_size: $chunk/; s/max_batch_size: .*/max_batch_size: 4/" "$X/tabby_config.yml" > "$X/$N/tabby_config.yml"
  echo "== $N"
  bash $S/serve.sh "$X/$N/tabby_config.yml" "$S/$N.log" | tail -2 | cut -c1-200
  grep -q "Model loaded" "$S/$N.log" || continue
  rm -f "$S/peak_$N"; bash $S/peak.sh "$S/peak_$N" & P=$!
  echo "idle $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  python3 $S/fresh.py "$X/$N/fresh.json" | tail -1
  python3 tools/concurrent_needle_bench.py --base-url http://127.0.0.1:8091 --model $MN --sessions 1 --target-tokens 128000 --extra-body '{"chat_template_kwargs":{"enable_thinking":false}}' --output "$X/$N/needle_128000.json" 2>&1 | grep -E "ttft" | cut -c1-230
  kill $P
  echo "peak $(cat "$S/peak_$N") MiB; load $(cut -d' ' -f1 /proc/loadavg)"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
done
echo ALLOC2_DONE
