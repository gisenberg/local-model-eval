# Hy4-flash EXL3 on the RTX PRO 6000

Tested 2026-11-30 on one RTX PRO 6000 Blackwell (97,887 MiB) with the Engram tables streamed from NVMe.

## Summary

Hy4-flash 3.5 bpw reaches a full 1,048,576-token context with a 4-bit KV cache and retrieves a needle at 1,000,010 prompt tokens.
4.0 bpw does not fit 1M on this card, but runs 640K and scored 22/22 on lightweight coding with reasoning on.
Both quants decode at about 62 tok/s at short context, 46 tok/s at 500K, and 40 tok/s at 1M.
Engram streaming barely touches the drive: NVMe reads averaged 6-49 MB/s with a 307 MB/s peak, because the hashed rows a prompt touches stay in the page cache.

| | 3.5 bpw | 4.0 bpw |
|---|---:|---:|
| Context and cache | 1,048,576, 4-bit K and V | 655,360, 4-bit K and V |
| VRAM after load | 91,336 MiB | 93,096 MiB |
| VRAM peak in the tests | 93,358 MiB (1M needle) | 94,566 MiB (650K needle) |
| Load time, including warmup | 55.9 s | 42.1 s |
| Smoke and tool checks | 7/7 | 7/7 |
| Lightweight coding, no_think | 21/22 | 21/22 |
| Lightweight coding, reasoning high | 16/22 | 22/22 |
| Decode, short prompt, median | 62.3 tok/s | 62.3 tok/s |
| 250K needle | pass, 72.9 s cold, 50.4 tok/s decode | pass, 72.7 s cold, 50.4 tok/s decode |
| 500K needle | pass, 3,145 tok/s prefill, 46.3 tok/s decode | pass, 3,169 tok/s prefill, 46.5 tok/s decode |
| Largest needle | 1,000,010 tokens: pass, 2,812 tok/s prefill, 39.8 tok/s decode | 650,001 tokens: pass, 2,989 tok/s prefill, 44.6 tok/s decode |

Pick 3.5 bpw when the 1M window matters, and 4.0 bpw when the window can stay under about 650K.
The KLD gap between them is 0.0228 against 0.0143, and the only coding difference was one 3.5 bpw reasoning answer with a syntax error in its test file.

## Model and stack

- Model: [turboderp/Hy4-flash-exl3](https://huggingface.co/turboderp/Hy4-flash-exl3), the `sc` quants.
  3.5 bpw is revision `9e0b1ad8ec0cc46faf2c3aa200d8cdbf9958f854` and 4.0 bpw is revision `f4b66a88b4d8937fec21ad695f6baa405105ee12`.
- Hy4-flash is Tencent's 220B-total model with about 12B active parameters.
  63.5B of the total is the Engram hashed n-gram table, a 64,680,645,120-byte `ngram_embedding.safetensors` shared by every quant (sha256 `879a78da57fffaf3b2f87aba44eb69859d84adfea1d4f75ae51b97fc8a8e0f10`).
  The two quant directories hard-link one copy of it.
- ExLlamaV3 `dev` at `58ae302` (2026-11-29), built for SM120 with CUDA 12.8 and torch 2.9.0+cu128.
- TabbyAPI at `220bcaa` (2026-11-28), with `ngram_ram: false`, so the Engram rows are gathered from disk with pread instead of loaded into RAM.
- Storage: Crucial T705 NVMe (`nvme0n1`), with about 22 GB of host RAM available for the page cache during the tests.
- Configs: [`configs/`](../experiments/hy4_flash_exl3_rtxpro6000/configs/).
  Both use `chunk_size: 2048`, `max_batch_size: 4`, and `cache_mode: "4,4"`.

## Memory

The ExLlamaV3 cache for Hy4-flash allocates the full length on all 42 layers, including the 30 sliding-window layers.
At 4-bit K and V that is about 20 GiB per million tokens.
3.5 bpw at 1M left 6.4 GB free after load and 4.4 GB at its peak, and the peak grew by about 2 GB during the long prefills.
4.0 bpw carries about 10 GB more weight than 3.5 bpw, so 1M at 4-bit would need about 103 GB.
At 640K it peaked at 94.6 GB, which leaves room for perhaps 700K but not 1M.

## Quality

The lightweight coding set is the four-problem, 22-test suite from `tools/rtxpro6000_coding_bench.py`, run once per configuration at temperature 0.
Reasoning is switched with the chat template's `reasoning_effort`, which accepts only `no_think` and `high`.
The single no_think miss in both quants is one A* test.
The 3.5 bpw high-reasoning A* answer spent 17,798 tokens and wrote `for dr: int, dc: int in (...)`, which is not valid Python, so pytest collected none of its 6 tests.
4.0 bpw with reasoning on passed all 22.
One sample per configuration cannot separate the two quants on quality; it only shows that both are usable.

The smoke checks (`scripts/smoke.py`) cover no_think arithmetic, high reasoning with a separate `reasoning_content`, a single tool call and its tool-result follow-up in both modes, and two parallel tool calls.
TabbyAPI's automatic tool format parsed Hy4's tool calls correctly in every case.

## Long context

The needle runs use `tools/concurrent_needle_bench.py` with one session, a needle at 60% depth in number-dense filler, and thinking off.
Each run then decodes 512 tokens on top of the cached prompt to measure decode at depth.
The runs at 500K and 1M reused 30% of the prompt from the previous run's cache, because the filler shares its prefix.
Prefill rates are measured on the new tokens only, as TabbyAPI reports them.

| Depth | Prefill | Decode at depth |
|---:|---:|---:|
| 250K | 3,437-3,451 tok/s | 50.4 tok/s |
| 500K | 3,145-3,169 tok/s | 46.3-46.5 tok/s |
| 650K | 2,989 tok/s | 44.6 tok/s |
| 1M | 2,812 tok/s | 39.8 tok/s |

A cold 1M prompt therefore takes about 6 minutes to prefill.

## Engram streaming

`scripts/disk_sampler.sh` sampled `nvme0n1` reads every second during each run.

| Run | Average read | Peak read |
|---|---:|---:|
| 3.5 bpw coding, no_think | 6 MB/s | 63 MB/s |
| 3.5 bpw 250K needle | 49 MB/s | 307 MB/s |
| 3.5 bpw 500K needle | 25 MB/s | 52 MB/s |
| 3.5 bpw 1M needle | 23 MB/s | 50 MB/s |
| 4.0 bpw 650K needle | 14 MB/s | 50 MB/s |

The drive is nowhere near a bottleneck, and decode speed matched between the quants, so the Engram path does not limit throughput here.
The working set will grow with more varied prompts, so a cold, diverse workload could read more than these runs did.

## Tool fixes from this run

- `tools/concurrent_needle_bench.py` now counts tokens through TabbyAPI's `/v1/token/encode`.
  It probes `/tokenize` once with a tiny body, because TabbyAPI resets the connection instead of answering 404 when an unknown route receives a multi-megabyte body.
- `tools/deepseek_v4_flash_exl3_bench.py` takes `--template-kwargs`, so it can drive models whose reasoning switch is not DeepSeek's.

## Not tested

- Concurrency: the cache is one shared 1M pool for up to 4 requests, so several long agents would split it.
- 5-bit or 6-bit caches for 3.5 bpw at 1M, which might fit in the remaining 4.4 GB.
- The DFly2 drafter, which these configs left disabled.
- SWE-bench or other agentic evaluations.
