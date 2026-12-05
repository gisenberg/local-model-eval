#!/usr/bin/env bash
# Serve Qwen4-35B-A3B FP8 through vLLM for the looped-adapter A/B.
#
# ARM picks what runs:
#   stock  the stock architecture, no plugin model, one pass per token.
#   t2     LoopedQwen4MoeForCausalLM, layers 12-27 run twice per token.
#   t3     LoopedQwen4MoeForCausalLM, layers 12-27 run three times per token.
#   t3zero t3 without the adapter. The plugin zero-initializes the loop
#          modules, which it documents as identical to stock; this arm checks
#          that the adapter, not the looped code path, changes the output.
# Both arms use the same image, checkpoint, KV dtype, compile mode and
# memory settings, so only the loop differs. MTP is off in every arm.
# The tokenizer mode is pinned because the architecture override makes vLLM
# fall back from its qwen4 chat encoder to the generic HF template.
#
# The PLE n-gram table stays on the GPU because the win-ci VM leaves too
# little host RAM for vLLM's default host offload.
set -euo pipefail

ARM=${ARM:?ARM must be stock, t2, t3 or t3zero}
IMAGE=${IMAGE:-local/vllm:qwen4-looped-33bc0dac}
MODEL_DIR=${MODEL_DIR:-/home/gisenberg/models/qwen4-35b-a3b-fp8-4d35041f}
ADAPTER_DIR=${ADAPTER_DIR:-/home/gisenberg/models/looped-qwen4-35b-a3b-7b08957d}
CACHE_DIR=${CACHE_DIR:-/home/gisenberg/models-nvme/.vllm-cache-qwen4-looped}
PORT=${PORT:-8099}
NAME=${NAME:-qwen4-looped-ab-${PORT}}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-64}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.90}

loop_env=()
arch_args=()
case "$ARM" in
  stock) ;;
  t2|t3)
    loop_env=(
      -e "VLLM_LOOPED_CKPT=/adapter/ckpt_best_alesha_v3.safetensors"
      -e "VLLM_LOOPED_NUM_PASSES=${ARM#t}"
      -e "VLLM_LOOPED_CD_OMEGA=0.0"
      -e "VLLM_LOOPED_CD_REF=first"
    )
    arch_args=(--hf-overrides '{"architectures":["LoopedQwen4MoeForCausalLM"]}')
    ;;
  t3zero)
    loop_env=(-e "VLLM_LOOPED_NUM_PASSES=3" -e "VLLM_LOOPED_CD_OMEGA=0.0")
    arch_args=(--hf-overrides '{"architectures":["LoopedQwen4MoeForCausalLM"]}')
    ;;
  *) echo "ARM must be stock, t2, t3 or t3zero, got $ARM" >&2; exit 1 ;;
esac

mkdir -p "$CACHE_DIR"
docker rm -f "$NAME" >/dev/null 2>&1 || true
# A stopped --rm container can still hold its name for a few seconds.
for _ in $(seq 60); do
  docker container inspect "$NAME" >/dev/null 2>&1 || break
  sleep 1
done
exec docker run --rm --init \
  --name "$NAME" \
  --gpus all --ipc host --network host \
  -e HF_HUB_OFFLINE=1 \
  "${loop_env[@]}" \
  -v "$MODEL_DIR:/model:ro" \
  -v "$ADAPTER_DIR:/adapter:ro" \
  -v "$CACHE_DIR:/root/.cache" \
  --entrypoint vllm \
  "$IMAGE" \
  serve /model \
  --served-model-name qwen4-35b-a3b \
  --host 127.0.0.1 --port "$PORT" \
  --trust-remote-code \
  --tokenizer-mode qwen4 \
  --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype": "fp8"}' \
  --engram-config '{"cpu_offload": false}' \
  --additional-config '{"gdn_prefill_backend": "triton"}' \
  --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --reasoning-parser qwen4 \
  "${arch_args[@]}"
