# Qwen4-35B-A3B on the RTX PRO 6000

Tested 2026-12-04 on one RTX PRO 6000 Blackwell (97,887 MiB), the day after release.

## Summary

Qwen4-35B-A3B fits four full 1M-token agents on this card at once.
RadixArk's NVFP4 checkpoint with the in-checkpoint MTP head and the model's native FP4 KV cache gives a 4,633,472-token pool, shared by up to 16 running requests at up to 1,048,576 tokens each.
Four concurrent 1M needles all passed, and four agents at about 1,004,000 tokens each kept 99.99-100% prefix-cache hits over three rounds.
One thinking request decodes at 236-267 tok/s, 200 tok/s at 1M depth, and about 140 tok/s each with four agents at 1M.
A cold 1M prompt prefills in about 81 seconds, about 12,300 tok/s.
Quality on the lightweight coding suite was 20/22 with thinking off and 21/22 with it on.

| | MTP, FP4 KV (deployed) | DFlash2, BF16 KV | No speculation, FP4 KV |
|---|---:|---:|---:|
| KV pool at 0.85 memory | 4,633,472 tokens (96 state slots) | 1,282,496 tokens (64 slots) | 6,254,144 tokens (64 slots) |
| Full 1M agents resident | 4 | 1 | 6 |
| Decode, one request, thinking at temperature 1.0 | 236-267 tok/s | 254-338 tok/s | 187 tok/s |
| Decode at 1M depth, one request | 200 tok/s | 168 tok/s | not measured |
| Aggregate decode at 8 requests | 1,023-1,050 tok/s | 1,111-1,115 tok/s | 1,017-1,026 tok/s |
| Aggregate decode at 12 requests | 1,293-1,318 tok/s | 1,248-1,358 tok/s | 1,347-1,356 tok/s |
| Cold 1M prefill | 81.3 s | 68.8 s | not measured |
| Mean speculative acceptance | 2.27 tokens per step | 2.92 tokens per step | none |

MTP is the deployed choice.
DFlash2 is up to about a quarter faster for one short request but slower at 1M depth, and it holds a quarter of the tokens.
Dropping speculation adds two more 1M agents but costs about 30% of single-request speed, and from 8 requests up the three modes give about the same total throughput.

## Model and stack

- Model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), 35B total with about 3B active, plus a 20B n-gram (PLE) embedding table and a 2B MTP head.
  The 40 layers are 10 Qwen Sparse Attention layers (2 KV heads of 256) and 30 Gated DeltaNet layers, so only a quarter of the layers keep a KV cache.
  The context window is 1,048,576 natively.
- Checkpoint: [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) at revision `7d83fac3c8f038eebf69d6373e332853fb5001a7`, 44 GB.
  The routed experts are NVFP4 and the n-gram table is FP8; everything else stays BF16, including the MTP head.
- Draft: [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) at revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`.
- Runtime: SGLang's day-0 image `lmsysorg/sglang:qwen4`, digest `sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd` (sglang `0.5.24.dev1+gcd1dc28`).
  The deployed image adds the local `max_tokens` clamp patch, built by `hosts/rtxpro6000/build-qwen4-sglang.sh` in opencode-config.
- Flags follow the SGLang cookbook's RTX PRO 6000 NVFP4 cell: FlashInfer Gated DeltaNet kernels, an FP8 QSA indexer, a BF16 recurrent state, 8,192-token prefill chunks, and the n-gram table kept on the GPU.
  The serve script is `hosts/rtxpro6000/serve-qwen4-sglang.sh` in opencode-config.

### Why SGLang and the NVFP4 checkpoint

The vLLM recipe serves the FP8 checkpoint and offloads the 20.5 GB n-gram table to host RAM by default.
The win-ci VM holds 97 GB of this host's 125 GB, which leaves about 21 GB available, so that placement would leave no headroom.
The SGLang cookbook's RTX PRO 6000 recipe keeps the NVFP4 experts and the FP8 n-gram table on the GPU instead, and it is marked verified for this card.
The cookbook also covers the DFlash2 draft, which the vLLM recipe does not.

## Memory and agent capacity

At a 0.85 memory fraction the server reports about 10 GB of GPU memory unused after startup, but long prefills take most of it back.
The GPU reached 96.7 GB during the four-agent 1M prefill and 93.0 GB during the retention test, so the memory fraction should not go higher.

Running requests are capped by the recurrent-state cache, not the KV pool.
Each running request takes 5 state slots, about 31 MB each, so the cookbook's 64 slots allow 12 requests.
The deployed script sets 96 slots for 16 requests, which moved about 236K tokens out of the KV pool.
More concurrent requests would need about 160 MB of state each.

The pool is shared at run time, so the agent count and the window trade against each other:

| Agents | Context each | Pool use |
|---:|---:|---:|
| 4 | 1,048,576 | 4.19M of 4.63M |
| 8 | 512K | 4.19M |
| 16 | 256K | 4.19M |
| 16 | 128K | 2.10M, the running-request cap binds first |

## Decode speed

`scripts/decode_bench.py` sends N requests at once with 16 different coding prompts, thinking at high effort, the model card's thinking sampling (temperature 1.0, top-p 0.95, top-k 20), and 1,024 output tokens each.
Each row is two trials.

| Requests | MTP, per request | MTP, total | DFlash2, per request | DFlash2, total | No speculation, per request | No speculation, total |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 237-267 | 235-264 | 254-338 | 252-335 | 187 | 186 |
| 2 | 220-231 | 405-428 | 231-287 | 397-543 | - | - |
| 4 | 184-185 | 647-654 | 198-226 | 635-766 | 153 | 587-607 |
| 8 | 142-144 | 1,023-1,050 | 156-173 | 1,111-1,115 | 128-129 | 1,017-1,026 |
| 12 | 120-123 | 1,293-1,318 | 130-133 | 1,248-1,358 | 113-114 | 1,347-1,356 |

Per-request numbers are medians in tok/s from the first streamed token.
At temperature 0 the coding bench's single-request decode was 334 tok/s with thinking off and 299 tok/s with it on.

## Long context

`tools/concurrent_needle_bench.py` placed a needle at 60% depth in number-dense filler with thinking off, then decoded 512 tokens on top of the cached prompt.

| Run | Retrieval | Prefill | Decode at depth |
|---|---|---|---|
| MTP, one 999,989-token prompt | pass | 81.3 s, about 12,300 tok/s | 200 tok/s |
| MTP, four prompts of about 1M at once | 4/4 pass | three new 1M prompts in 217 s, run one after another | 137-144 tok/s each, about 560 tok/s total |
| DFlash2, one 999,989-token prompt | pass | 68.8 s, about 14,500 tok/s | 168 tok/s |

In the four-agent run the first session's prompt was already cached from the single run, and the decode phase served every follow-up from the prefix cache in 0.13-0.45 s.

### Prefix cache with four agents

`tools/prefix_cache_retention_probe.py` sent four sessions of about 1,004,000 tokens each, then continued every conversation for three rounds, the way an agent harness appends turns.
Every continuation hit 99.99-100% of its prompt in the cache and returned in 0.24-0.27 s, with 4.02M tokens resident.
Qwen4's attention layers keep full KV with no sliding window, so the eviction problem that ruled SGLang out for Inkling-2-Mini does not arise here.

### Prefill blocking decode

SGLang runs queued prefill ahead of decode.
`scripts/prefill_interference.py` streams one long answer and sends a cold 500K prompt five seconds in.

| Setting | Longest decode gap | Decode during the prefill | 500K prefill time |
|---|---:|---:|---:|
| Default | 35.5 s | stopped | 36.1 s |
| `--prefill-decode-interval 16` | 0.6 s | about 22% of normal | 46.2 s |

The deployed script sets the interval to 16, so one agent's cold prompt no longer freezes the others, at the cost of a 28% slower cold prefill.

## Quality and protocol

The lightweight coding suite is the four-problem, 22-test set from `tools/deepseek_v4_flash_exl3_bench.py`, run once per setting at temperature 0 with up to 32,768 output tokens.

| Thinking | Score | Misses |
|---|---:|---|
| Off | 20/22 | two A* tests |
| High | 21/22 | one string-processor test |

`scripts/smoke.py` passed 7/7 against both the MTP and DFlash2 servers: thinking-off arithmetic, high reasoning with a separate `reasoning_content`, a tool call and its follow-up in both modes, and two parallel tool calls.
Through llama-swap it passed 6/7, because the parallel check got one call.
Repeating that check showed the model sometimes makes only one of the two calls when thinking is off: 16 of 20 runs at temperature 0 and 0.7 made both calls, and a second batch of 20 at 0.7 made both in 15.
The one-call responses were 37 tokens against 53-63 for two calls, so the model emitted a single call and the parser dropped nothing.
With thinking on, all 20 runs made both calls.
An agent harness simply asks for the second file on the next turn.

Image input works through llama-swap: a two-color test image was described correctly.

Requests switch thinking with the top-level `reasoning_effort` (`none`, `low`, `high`, `xhigh`) or `chat_template_kwargs.reasoning_effort` (`off`, `low`, `high`, `xhigh`).

## Serving notes

- The first start compiled TileLang and FlashInfer kernels for about 9 minutes.
  Later starts take 111-172 seconds with the cache in `models-nvme/.sglang-cache-qwen4`, and the first request through llama-swap returned after 133 seconds.
- `--language-only` is rejected for this architecture, so the vision encoder loads; it is small and enables image input.
- Upstream SGLang returns HTTP 400 when the prompt plus `max_tokens` exceeds the window.
  opencode sends a 131,072-token output budget, which would cap prompts at 917,504 tokens, so the deployed image clamps `max_tokens` to the remaining window instead.
- The DFlash2 configuration needs `--kv-cache-dtype bf16` for the target as well as the draft.
  The cookbook warns that DFlash2 needs a capture change missing from the published image, but this image already captured the hidden states and DFlash2 ran correctly.
- `--enable-cache-report` makes usage report cached prompt tokens.

## Not tested

- The FP8 or BF16 checkpoints, and vLLM.
- SWE-bench or other agentic evaluations.
- More than 16 running requests, smaller prefill chunks, or other prefill-decode intervals.
- The `--moe-runner-backend flashinfer_cutlass` option the cookbook suggests for long-prompt TTFT at high concurrency.
