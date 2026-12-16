#!/bin/bash
S=/tmp/claude-1000/s/854192988436/scratchpad; cd ~/git/gisenberg/local-model-eval || exit 1
X=$PWD/experiments/deepseek_v41_flash_1214_exl3_2.25bpw; MN=deepseek-v41-flash-1214-exl3-2.25bpw-17283547; export EXL3_MOE_CPU_PROMOTE_BUDGET=16
nd(){ python3 tools/concurrent_needle_bench.py --base-url http://127.0.0.1:8091 --model $MN --sessions 1 --target-tokens $1 --timeout 1800 --extra-body '{"chat_template_kwargs":{"enable_thinking":false}}' --output $2 2>&1 | grep -E "ttft|FAIL" | cut -c1-230; }
for split in 170 174 178; do N=ctx512k_split${split}_chunk32768; mkdir -p $X/$N
sed "s/^  max_seq_len: .*/  max_seq_len: 524288/; s/^  cache_size: .*/  cache_size: 524288/; s/cpu_moe_split_experts: .*/cpu_moe_split_experts: $split/; s/chunk_size: .*/chunk_size: 32768/; s/max_batch_size: .*/max_batch_size: 4/" $X/tabby_config.yml > $X/$N/tabby_config.yml
bash $S/serve.sh $X/$N/tabby_config.yml $S/final3.log | tail -1 | cut -c1-160; grep -q "Model loaded" $S/final3.log && break; done
echo "== chosen $N"; bash $S/peak.sh $S/peak_final3 & P=$!
python3 $S/fresh.py $X/$N/fresh.json; echo "== 500K"; nd 500000 $X/$N/needle_500000.json; echo "peak $(cat $S/peak_final3)"; free -g | sed -n 2,3p
for m in no-think native; do echo "== coding $m"; python3 tools/deepseek_v4_flash_exl3_bench.py --base-url http://127.0.0.1:8091/v1 --model $MN --mode $m --warmups 0 --runs 1 --output-dir $X/$N/coding_$m 2>&1 | tail -7 | cut -c1-300; done
echo "== API smoke"; python3 tools/mimo_v25_api_smoke.py --base-url http://127.0.0.1:8091/v1 --model $MN --output $X/$N/api_smoke.json --reasoning optional 2>&1 | grep TOTAL
echo "== baseline 120K"; nd 120000 $X/$N/needle_120000_baseline.json
echo "== win-ci stand-in: 33 GiB locked"; sudo -n python3 $S/hog.py 1500 > $S/hog.log 2>&1 & H=$!; for i in $(seq 60); do grep -q locked $S/hog.log && break; sleep 1; done; cat $S/hog.log; free -g | sed -n 2,3p
python3 $S/fresh.py $X/$N/fresh_hog33.json | tail -1; nd 121000 $X/$N/needle_121000_hog33.json; free -g | sed -n 2,3p
echo "== plus 8 busy CPU threads"; for i in 1 2 3 4 5 6 7 8; do timeout 600 sha256sum /dev/zero & done
python3 $S/fresh.py $X/$N/fresh_hog33_cpu8.json | tail -1; nd 122000 $X/$N/needle_122000_hog33_cpu8.json; pkill -x sha256sum
sudo -n pkill -x -f "python3 $S/hog.py 1500"; kill $P; echo "peak $(cat $S/peak_final3) MiB"; sudo -n dmesg | tail -50 | grep -iE "oom|killed" ; echo FINAL3_DONE
