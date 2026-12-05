# Results

This folder is the analysis and reference output for the local-model-eval project. The benchmarks themselves live in `experiments/`; the per-experiment scripts live in `tools/`. This folder is where the *findings* land.

## Where to start (by question)

| If you're asking... | Read this |
|---|---|
| "What hardware should I buy for local LLM inference?" | **[HARDWARE_SHORTLIST.md](HARDWARE_SHORTLIST.md)** — buyer's guide covering M4/M5 Max, M3 Ultra Studio, RTX 5090, RTX Pro 6000 Blackwell, DGX Spark, L40S. Mix of our own measurements and cited third-party benchmarks. |
| "What are the specs of the machines you benchmarked?" | **[HARDWARE_SPECS.md](HARDWARE_SPECS.md)** — spec sheet + side-by-side throughput on the same models for the machines we benchmarked directly. |
| "Which model should I run on my `<platform>`?" | The matching `MODEL_RANKINGS_<platform>.md` file. Each is a self-contained tier list with quality scores, throughput, quirks. |
| "How big a context window can I fit on `<5090 / M4 Max>`?" | **[CONTEXT_CAPACITY.md](CONTEXT_CAPACITY.md)** — cross-platform. 5090: KV compression is the first lever (spill-to-RAM failure mode). M4 Max: lower `-ub` is the first lever (OOM failure mode). |
| "Should I use TurboQuant KV compression on my hardware?" | **[TURBOQUANT.md](TURBOQUANT.md)** — cross-platform doc. Short answer: yes always on the 5090, only when the model can't load with f16 on the M4 Max. |
| "Should I use RotorQuant (the newer K-only Givens quantizer)?" | **[ROTORQUANT.md](ROTORQUANT.md)** — cross-platform. Short answer: yes on M4 Max for dense GQA ≥27B, yes on Spark for hybrid-attention MoE like Qwen3.5-122B, never on GLM-4.5-Air (broken output), no on the 5090 (turbo4 already wins). |
| "How do the local models compare on SWE-bench Lite?" | **[SWEBENCH_LITE_RTXPRO6000.md](SWEBENCH_LITE_RTXPRO6000.md)** - eleven-deployment comparison on the same 300-instance harness, led by Qwen3.8 FP8 + MTP-3 at 206/300. |
| "Is Laguna S 2.1 NVFP4 ready for agentic use on an RTX Pro 6000?" | **[LAGUNA_S_2_1_RTXPRO6000.md](LAGUNA_S_2_1_RTXPRO6000.md)** - pinned vLLM, FlashInfer, and DFlash measurements plus the failed tool-schema gate. |
| "Can MiMo V2.5 run at 250K context on one RTX Pro 6000?" | **[MIMO_V2_5_IQ2_RTXPRO6000.md](MIMO_V2_5_IQ2_RTXPRO6000.md)** - pinned IQ2 GGUF, 250K retrieval evidence, API tool checks, bounded-reasoning quality, and a 3/5 SWE-bench Lite canary. |
| "Did DeepSeek V4 Flash or Ornith work on the 96 GB card?" | **[DEEPSEEK_V4_FLASH_RTXPRO6000.md](DEEPSEEK_V4_FLASH_RTXPRO6000.md)** and **[ORNITH_RTXPRO6000.md](ORNITH_RTXPRO6000.md)** - the DeepSeek report compares EXL3 and GGUF quants at 256K, including memory placement, throughput, lightweight quality, 250K retrieval, and matched SWE-agent canaries. |
| "How did Muse Glimmer 30B FP8 + DFlash perform?" | **[MUSE_GLIMMER_RTXPRO6000.md](MUSE_GLIMMER_RTXPRO6000.md)** - reproducible serving stack, DFlash A/B, concurrency scaling, and the 129/300 SWE-bench Lite result. |
| "How should I run Nemotron 3.5 Lightning on the 96 GB card?" | **[NEMOTRON_3_5_LIGHTNING_RTXPRO6000.md](NEMOTRON_3_5_LIGHTNING_RTXPRO6000.md)** - pinned NVFP4, DSpark and DFlash comparison, 250K retrieval evidence, protocol checks, and reasoning-control caveats. |
| "What is the opencode daily driver on the 96 GB card, and how many agents fit?" | **[INKLING2_MINI_RTXPRO6000.md](INKLING2_MINI_RTXPRO6000.md)** - Inkling-2-Mini on vLLM with FP8 KV and DSpark: a 3.52M-token pool shared by 16 requests at up to 1M each, 22/22 lightweight, three concurrent 985K needles, prefix-cache retention tests, and why SGLang was rejected. |
| "How many 1M agents fit with Qwen4-35B-A3B on the 96 GB card, and how fast are they?" | **[QWEN4_35B_A3B_RTXPRO6000.md](QWEN4_35B_A3B_RTXPRO6000.md)** - NVFP4 + MTP on SGLang with the native FP4 KV cache: a 4.63M-token pool, four concurrent 1M needles, 100% prefix hits with four 1M agents, 236-267 tok/s single and 200 tok/s at 1M, and the MTP, DFlash2, and no-speculation tradeoffs. |
| "Does the Looped-Qwen4-35B-A3B adapter improve coding?" | **[LOOPED_QWEN4_35B_A3B_RTXPRO6000.md](LOOPED_QWEN4_35B_A3B_RTXPRO6000.md)** - No: 197/350 for both stock and three passes on all 175 LiveCodeBench v6 problems (95% interval -3.7 to +3.7 points), at 39% of the throughput and 43% of the KV pool. |
| "Can Hy4-flash reach 1M context on the 96 GB card with Engram tables on NVMe?" | **[HY4_FLASH_EXL3_RTXPRO6000.md](HY4_FLASH_EXL3_RTXPRO6000.md)** - EXL3 3.5 bpw reaches 1M with a 4-bit cache and passes a 1M needle; 4.0 bpw tops out near 650K with 22/22 lightweight; Engram streaming reads only tens of MB/s. |
| "How does Qwen3.8-27B run on the 96 GB card?" | **[QWEN38_RTXPRO6000.md](QWEN38_RTXPRO6000.md)** - official FP8 + MTP-3 at native 262K context, including safe VRAM headroom, 250K retrieval, throughput scaling, and reasoning-effort findings. |
| "Give me the whole story in four pictures." | **[charts/](charts/)** — quality-vs-speed scatter, quantization cliff heatmap, KV compression bars, hardware head-to-head. Regenerated by [`../tools/generate_charts.py`](../tools/generate_charts.py). |

## Per-platform docs

### RTX 5090 (workstation, 32 GB GDDR7, Windows + WSL2)

- [MODEL_RANKINGS_5090.md](MODEL_RANKINGS_5090.md) — tier list with quality scores, throughput, TTFT (corrected after a Windows `requests`/`urllib3` bug). Includes a free-tier API model comparison (GPT-OSS 120B, MiniMax M2.5/M2.7) at the end.

### MacBook Pro M4 Max (Apple Silicon, 36 GB unified, Metal)

- [MODEL_RANKINGS_M4MAX.md](MODEL_RANKINGS_M4MAX.md) — tier list, includes MLX vs llama.cpp comparison.

### NVIDIA DGX Spark (GB10 Grace Blackwell, 128 GB unified, Linux/aarch64)

- [MODEL_RANKINGS_SPARK.md](MODEL_RANKINGS_SPARK.md) — bandwidth-bound lineup, MoE-favorable. Includes deep-dive sections on the 35B-A3B-vs-122B-A10B question and MiniMax M2.5/M2.7 with the empty-think template workaround.

### NVIDIA RTX Pro 6000 Blackwell (workstation, 96 GB GDDR7, Ubuntu)

- [MODEL_RANKINGS_RTXPRO6000.md](MODEL_RANKINGS_RTXPRO6000.md) — tier list for the 96 GB class, stock llama.cpp (Vulkan + CUDA).
- [SWEBENCH_LITE_RTXPRO6000.md](SWEBENCH_LITE_RTXPRO6000.md) - full 300-instance SWE-bench Lite comparison across eleven deployments. Headline: **Qwen3.8-27B FP8 + MTP-3 leads at 206/300 (68.7%)**, while SGLang + MTP-4 reaches 196/300 (65.3%).
- [QWEN36_RTXPRO6000.md](QWEN36_RTXPRO6000.md) — Qwen3.6 deep dives: RULER long-context (48/48 at 1M via YaRN ×4), Opus-Reasoning-Distilled coding-bench regression (21/22 → 10/22, but +3.7 pp on SWE-bench Lite), and NVFP4 vs FP8 vs BF16 precision comparison on Qwen3.6-27B dense.
- [LAGUNA_S_2_1_RTXPRO6000.md](LAGUNA_S_2_1_RTXPRO6000.md) - Laguna S 2.1 NVFP4 with the matched July 27 DFlash draft, vLLM 0.26 serving evidence, lightweight quality, and the aborted five-case schema-adherence gate.
- [MIMO_V2_5_IQ2_RTXPRO6000.md](MIMO_V2_5_IQ2_RTXPRO6000.md) - MiMo V2.5 UD-IQ2_XXS at 262K allocation with a real 250K retrieval pass, native API tool calls, 22/22 coding with bounded reasoning, and a 3/5 SWE-bench Lite canary.
- [DEEPSEEK_V4_FLASH_RTXPRO6000.md](DEEPSEEK_V4_FLASH_RTXPRO6000.md) - DeepSeek V4 Flash 0731 EXL3 and GGUF quants at a 262K allocation, with the recommended EXL3 2.04 bpw configuration reaching 22/22, 95 tok/s, a successful 250K retrieval probe, and 121/300 on full SWE-bench Lite.
- [MUSE_GLIMMER_RTXPRO6000.md](MUSE_GLIMMER_RTXPRO6000.md) - Muse Glimmer 30B FP8 with DFlash-15 at 131K context, including 22/22 lightweight quality, 120 tok/s single-stream decode, 626 tok/s at eight streams, and 129/300 on full SWE-bench Lite.
- [NEMOTRON_3_5_LIGHTNING_RTXPRO6000.md](NEMOTRON_3_5_LIGHTNING_RTXPRO6000.md) - Nemotron 3.5 Lightning 30B-A3B NVFP4 at 262K context, including DSpark and DFlash A/B measurements, 250K retrieval, and reasoning-control findings.
- [INKLING2_MINI_RTXPRO6000.md](INKLING2_MINI_RTXPRO6000.md) - Inkling-2-Mini on vLLM with FP8 KV and DSpark at 1M context, including the context-window and agent-count permutations of its 3.52M-token pool, 22/22 lightweight quality, and the SGLang prefix-cache failure.
- [QWEN4_35B_A3B_RTXPRO6000.md](QWEN4_35B_A3B_RTXPRO6000.md) - Qwen4-35B-A3B NVFP4 through SGLang, comparing MTP with FP4 KV, DFlash2 with BF16 KV, and no speculation on pool size, decode speed, 1M needles, prefix retention, prefill blocking, and lightweight quality.
- [LOOPED_QWEN4_35B_A3B_RTXPRO6000.md](LOOPED_QWEN4_35B_A3B_RTXPRO6000.md) - The Looped-Qwen4-35B-A3B recurrent-depth adapter against stock Qwen4-35B-A3B FP8 on vLLM: a paired LiveCodeBench v6 A/B, throughput and KV cost, and a logprob check that the adapter was active.
- [HY4_FLASH_EXL3_RTXPRO6000.md](HY4_FLASH_EXL3_RTXPRO6000.md) - Hy4-flash EXL3 3.5 and 4.0 bpw through TabbyAPI with streamed Engram tables, covering memory at 1M and 640K, tool checks, lightweight quality, needles up to 1M, and NVMe read rates.
- [QWEN38_RTXPRO6000.md](QWEN38_RTXPRO6000.md) - Qwen3.8-27B FP8 at 262K context, including vLLM and SGLang serving, 250K retrieval, lightweight quality, and the 206/300 SWE-bench Lite winning result.
- [ORNITH_RTXPRO6000.md](ORNITH_RTXPRO6000.md) — Ornith 1.0 35B Q8 feasibility check. Four 262K slots fit comfortably and decode is fast, but the run was aborted at 29 SWE-bench Lite predictions because the agent loop burned the 75-call ceiling and produced runaway generations.

### NVIDIA L40S (datacenter, 46 GB, Linux)

- [MODEL_RANKINGS_L40S.md](MODEL_RANKINGS_L40S.md) — single-node tier list for the datacenter 46 GB class.

## Cross-platform docs

- [HARDWARE_SPECS.md](HARDWARE_SPECS.md) — measured spec sheet + side-by-side throughput on the same models, for the machines benchmarked directly.
- [HARDWARE_SHORTLIST.md](HARDWARE_SHORTLIST.md) — broader buyer's guide including machines we cite third-party benchmarks for.
- [CONTEXT_CAPACITY.md](CONTEXT_CAPACITY.md) — what fits at what context. Distinct failure modes per platform: 5090 silent spill to system RAM via PCIe; M4 Max hard OOM at the Metal working-set ceiling.
- [TURBOQUANT.md](TURBOQUANT.md) — TurboQuant KV compression across all platforms. 5090 wants turbo4; M4 Max wants f16. Includes per-model optimal configs, thinking-budget-exhaustion findings, NVFP4-turbo comparison.
- [ROTORQUANT.md](ROTORQUANT.md) — RotorQuant K-only / symmetric configs across all platforms. +19% on dense GQA on M4 Max, quality uplift on Qwen3.5-122B on Spark, broken on GLM-4.5-Air, no-op on 5090.

## Charts

Four cross-platform summary charts. Regenerate via `python3 ../tools/generate_charts.py`:

- [`charts/01_quality_vs_speed.png`](charts/01_quality_vs_speed.png) — coding pass rate vs decode tok/s for every measured (hardware, model, quant) config.
- [`charts/02_quant_cliff.png`](charts/02_quant_cliff.png) — model × quant heatmap showing where quality collapses.
- [`charts/03_kv_compression.png`](charts/03_kv_compression.png) — f16 vs planar3 vs turbo4 throughput per hardware + model; makes the 5090-vs-Mac asymmetry obvious.
- [`charts/04_hardware_bars.png`](charts/04_hardware_bars.png) — same model across 5090, Pro 6000, M4 Max, Spark, L40S.

## Raw data

- [`raw/`](raw/) — raw benchmark JSONs and intermediate outputs from the LM Studio era. Per-experiment outputs from later runs live in [`../experiments/`](../experiments/).

## Naming convention

Platform-specific files use `<TYPE>_<PLATFORM>.md`:

- `<TYPE>` is one of: `MODEL_RANKINGS`, `SWEBENCH_LITE`, `QWEN36` (per-platform Qwen3.6 deep dives)
- `<PLATFORM>` is one of: `5090`, `M4MAX`, `SPARK`, `RTXPRO6000`, `L40S`

Cross-platform docs (`HARDWARE_*.md`, `CONTEXT_CAPACITY.md`, `TURBOQUANT.md`, `ROTORQUANT.md`, this `README.md`) don't have a platform suffix.

Future per-platform additions (if we benchmark more hardware) should follow the same pattern.

## Reading order if you're new to the repo

1. Start at the [top-level README](../README.md) for the overall project framing and methodology.
2. Read [HARDWARE_SHORTLIST.md](HARDWARE_SHORTLIST.md) to see which hardware classes are on the table and why.
3. Pick the platform that matches what you have and read its `MODEL_RANKINGS_<platform>.md`.
4. If you're hitting OOMs or want long contexts, read [CONTEXT_CAPACITY.md](CONTEXT_CAPACITY.md).
5. If your model fits on multiple machines and you want to understand the speed/quality tradeoffs, read [HARDWARE_SPECS.md](HARDWARE_SPECS.md).

The KV-compression docs ([TURBOQUANT.md](TURBOQUANT.md) and [ROTORQUANT.md](ROTORQUANT.md)) are deep dives — only worth reading if you're specifically interested in KV cache compression (5090: very useful; M4 Max: situational).
