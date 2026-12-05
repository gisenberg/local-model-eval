# Looped-Qwen4-35B-A3B on the RTX PRO 6000

Tested 2026-12-05 on one RTX PRO 6000 Blackwell (97,887 MiB), the day the adapter was published.

## Summary

The looped adapter did not change LiveCodeBench v6 results on this card.
Stock Qwen4-35B-A3B and the adapter at three passes each solved 197 of 350 samples (56.3%) on all 175 v6 problems, two samples each, with the same seeds.
The paired difference is 0.0 points with a 95% interval of -3.7 to +3.7 points, which rules out the +18.3 points the model card reports on a 60-problem subset.
Looping cost about 60% of the throughput and more than half of the KV pool.

| | Stock | Looped, T=3 |
|---|---:|---:|
| LiveCodeBench v6, 175 problems x 2 samples | 197/350 (56.3%) | 197/350 (56.3%) |
| Easy | 83/86 (96.5%) | 80/86 (93.0%) |
| Medium | 68/104 (65.4%) | 71/104 (68.3%) |
| Hard | 46/160 (28.7%) | 46/160 (28.7%) |
| Hit the 28,672-token limit | 110 | 113 |
| Pass rate when the answer finished | 82.1% | 83.1% |
| Mean completion tokens | 12,175 | 12,497 |
| Problems where the arm scored higher | 15 | 14 |
| KV pool at 0.90 memory, FP8 KV, 32K window | 1,380,775 tokens | 598,863 tokens |
| Decode, one request | about 120-140 tok/s | about 65-80 tok/s |
| Aggregate decode, 64 requests | 2,052 tok/s | 803 tok/s |
| Wall time for the 350 samples | about 35 min | about 95 min |

The deployed SGLang setup in [QWEN4_35B_A3B_RTXPRO6000.md](QWEN4_35B_A3B_RTXPRO6000.md) stays the daily driver.

## What the adapter is

[sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) at revision `7b08957d6bf36562a825e3c248285c37f6c361b6` is a 105 MB add-on for the unchanged base weights.
At run time layers 12-27 run two or three times per token, and small trained modules mix the passes.
The checkpoint is from training step 40, and every LoRA `B` matrix in it is exactly zero, which this test confirmed by reading the tensors.
Its held-out loss gain is 0.0075 nats at three passes.

The published scorecard used one sample per problem at temperature 1.0 on 60 to 164 problems per suite.
Its own single-pass control is mathematically the stock model, as the scorecard notes, yet it scored 40.0% on LiveCodeBench against stock's 48.3%.
That 8-point gap between identical models is the run-to-run noise on 60 samples, about half of the claimed gain.

## Setup

- Base: [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) at revision `4d35041fcd017a5608bd83bb65388757919d029c`, the checkpoint the adapter was trained and evaluated on.
- Runtime: `vllm/vllm-openai:qwen4` at digest `sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286`, plus the `vllm_looped_qwen38` plugin from [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) at commit `33bc0dacf2509f761767db10661c7701b78a5907`.
  The plugin was read before installing; it has no subprocess, eval, or pickle use, and its only network call is an adapter auto-download for the Qwen3.8 model, which this setup does not reach.
- Both arms used the same image, checkpoint, FP8 KV cache, FP8 indexer cache, whole-decode CUDA graphs, 32,768-token window, and 64 sequences.
  MTP was off in both, because the plugin drops the MTP weights.
- The n-gram table stayed on the GPU, because the win-ci VM leaves too little host RAM for vLLM's default host offload.
- The looped arm used the `alesha_v3` checkpoint at three passes with LoopCD off (`VLLM_LOOPED_CD_OMEGA=0.0`), the headline configuration.

The architecture override makes vLLM fall back from its `qwen4` chat encoder to the generic Hugging Face template.
The serve script pins `--tokenizer-mode qwen4`, which the stock arm selects on its own, so both arms render the same prompt.

## Benchmark

`scripts/lcb_generate.py` sends all 175 problems of LiveCodeBench v6 (`test6.jsonl` at dataset revision `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`, January to April 2025) with LiveCodeBench's code-generation prompt.
Sampling matches the published scorecard: high reasoning effort, temperature 1.0, top-p 0.95, top-k 20, and up to 28,672 output tokens.
Each problem and sample has a fixed seed, so both arms see the same seeds.

`scripts/lcb_grade.py` runs in a container with no network and grades against all public and private tests.
Grading is stop-only, so a response cut off by the token limit fails.
Each test runs in a fresh process with a 6-second limit, and output comparison follows LiveCodeBench's line and number matching.
The grader passed known-good solutions and failed a wrong answer, a syntax error, and a cut-off response before the run.

`scripts/compare.py` scores each problem by its mean over samples and reports a bootstrap interval over problems and a sign test.

Most failures in both arms were the token limit: 110 of stock's 153 failures and 113 of the looped arm's 153.
When an answer finished, both arms passed about 82-83% of the time, so the looped arm neither reasoned more briefly nor answered more accurately.

## Checking that the adapter was active

The plugin's log output does not reach the vLLM log, so neither its load message nor its no-checkpoint warning appears.
`tools/prompt_logprob_compare.py` instead scored three of the stock arm's answers on each server.

| Comparison | Top-1 agreement | Mean absolute logprob difference |
|---|---:|---:|
| Stock against itself | 100% | 0.000 |
| Stock against three passes without the adapter | 96.4% | 0.078 |
| Three passes without the adapter against three passes with it | 96.9% | 0.074 |

The adapter changes the model's predictions as much as the looped code path itself does, so it was loaded during the run.
The plugin documents its zero-adapter path as exactly the stock model, but on this vLLM build it differs from stock by 0.078.

## Not tested

- Two passes, LoopCD, or the `ckpt_best` checkpoint.
- The other suites in the published scorecard, including AIME and BFCL.
- Prefix caching, long context, or the NVFP4 checkpoint with the adapter.
