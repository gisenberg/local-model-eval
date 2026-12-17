# DeepSeek V4.1 Flash 1214 EXL3 on RTX PRO 6000

Tested 2026-12-15 through 2026-12-17 on one RTX PRO 6000 Blackwell (97,887 MiB) with 125 GiB of host RAM.

## Outcome

The community 2.25 bpw EXL3 quant runs on one card with its routed experts split between VRAM and host RAM.
The chosen configuration has a 524,288-token window, decodes at about 58 tok/s, and reads a cold 500K prompt in 226 seconds.
The `deepseek-v41-flash` route in `opencode-config` first used this configuration and now uses the 1M one, with reasoning off by default.
SWE-bench was not run.

## Pinned inputs

| Component | Pin |
|---|---|
| Quant | `joaosump/DeepSeek-V4.1-Flash-1214-EXL3-2.25bpw` at `17283547d6355d2c0253a93eab3c170ffd094ebf` |
| Engram tables | shards 47 and 48 of `deepseek-ai/DeepSeek-V4.1-Flash-1214` at `8108c1f477ea07125394e8be834696f6f9b13cfe` |
| ExLlamaV3 | dev `96ddfb9` (1.7.4) |
| TabbyAPI | `9c60108` |
| PyTorch | 2.9.0+cu128 |

turboderp had not published a 1214 quant when this was tested.
The raw Engram shards repeat four `engram.*` tensors each that the quant already contains, and ExLlamaV3 uses whichever file it scans last.
`fix_engram_headers.py` hides the duplicates so one file's weight cannot pair with the other's scale.

## Configuration

| Setting | Value |
|---|---|
| Context and cache | 524,288 tokens, FP16, 1.6 GiB |
| Experts per layer | 210 of 384 in VRAM, 174 in RAM |
| Prefill chunk | 32,768 tokens |
| Promotion budget | 16 per step |
| Drafter | off |
| Peak VRAM | 96,652 MiB |
| Host RAM | about 67 GiB |

Only 4 of 40 layers own a full-length cache, so a 1M window would cost another 1.6 GiB.
Deep prefills also need more working memory, so a usable 1M configuration keeps 198 experts in VRAM; see the 750K and 1M section.

## Results on the chosen configuration

| Check | Result |
|---|---|
| Decode, six fresh prompts | 57.7 tok/s |
| 500K needle | pass, 226 s cold, about 2,210 tok/s prefill |
| Follow-up at 500K | 1.3 s to first token, 55.5 tok/s |
| API and tool calls | 7/7 |
| Coding, reasoning off, temperature 0 | 22/22 |
| Coding, reasoning off, temperature 1, three runs | 21/22, 21/22, 21/22 |
| Coding, reasoning on, temperature 0, 16K limit | 5/22, three of four answers looped |
| Coding, reasoning on, temperature 1, 16K limit, three runs | 16/22, 16/22, 10/22 |
| Coding, reasoning on, temperature 1, 48K limit, one run | 22/22 |

Every reasoning failure at temperature 1 was an answer that reached the 16,384-token limit.
The LRU cache problem took 443 seconds with the 48K limit.
All reasoning runs used `reasoning_effort: low`.

## Tuning

Other jobs shared the host during parts of the sweep, so differences of a few tok/s are within noise.

| Context | Experts in VRAM | Chunk | Decode | Cold 128K |
|---|---:|---:|---:|---:|
| 512K | 176 | 8,192 | 45.6 tok/s | 67.4 s |
| 512K | 220 | 8,192 | 47.8 tok/s | 68.7 s |
| 1M | 220 | 8,192 | 52.2 tok/s | 67.8 s |
| 512K | 212 | 16,384 | 52.1 tok/s | 56.9 s |
| 512K | 218 | 16,384 | 36.9 tok/s (busy host) | 63.3 s |
| 512K | 198 | 32,768 | 52.2 tok/s | 52.0 s |

Larger prefill chunks helped more than extra experts in VRAM.
After warm-up about 97% of expert calls already ran on the GPU, because ExLlamaV3 promotes the experts in use.
Promotion budgets of 6, 16, and 32 gave similar decode speeds.
Repeating one prompt reached 87 tok/s, which overstates normal use.

The 1214 DSpark drafter, quantized to 4 bpw, had about 75% of its drafts accepted but was slower: 57 to 61 tok/s against 79 to 87 on the same repeated prompt.
The two runs used slightly different expert splits.

## 750K and 1M

These runs used a 1,048,576-token FP16 cache and 32,768-token chunks, with win-ci running at 32 GiB.
Each prompt had its own filler, so no prefix was cached.

| Prompt | Experts in VRAM | Cold prefill | Rate | Needle | Follow-up first token | Decode at depth | Peak VRAM |
|---|---:|---:|---:|---|---:|---:|---:|
| 749,979 | 205 | 368 s | 2,036 tok/s | pass | 2.3 s | 51.8 tok/s | 97,092 MiB |
| 1,040,000 target | 205 | out of memory after 402 s | - | - | - | - | 97,234 MiB |
| 1,039,998 | 198 | 554 s | 1,877 tok/s | pass | 2.5 s | 45.3 tok/s | 96,034 MiB |

Keeping 208 experts in VRAM did not load.
Decode on the six fresh prompts was 53.5 tok/s with 205 experts and 52.9 with 198.
About 18 GiB of host RAM stayed available with win-ci and the 1M server both running.
Each depth has one completed run.

## GPU power cap

Except for the runs in this section, all results here were measured with the GPU capped at 350 W.
The host now uses the card's 600 W maximum.
These runs used the 1M configuration with 198 experts in VRAM, and every needle passed.

| Cap | Cold 128K runs | Mean | Rate | Against 350 W | Peak temperature |
|---|---|---:|---:|---:|---:|
| 350 W | 51.5, 51.7 s | 51.6 s | 2,480 tok/s | - | 60 C |
| 450 W | 46.0, 47.5 s | 46.7 s | 2,740 tok/s | +10% | 67 C |
| 500 W | 44.7, 43.6, 45.4 s | 44.5 s | 2,870 tok/s | +16% | 70 C |
| 550 W | 42.0, 45.4, 44.9 s | 44.1 s | 2,900 tok/s | +17% | 72 C |
| 600 W | 43.1, 41.5, 40.2, 42.4 s | 41.8 s | 3,060 tok/s | +23% | 75 C |

Runs at one cap differed by up to 3.3 seconds, so 500 W and 550 W cannot be told apart.
Decode draws about 280 W and did not improve with a higher cap; it was measured at 350, 450, and 600 W.

One cold 749,980-token prompt at 600 W took 292 seconds, or 2,564 tok/s, against 368 seconds at 350 W.
The 350 W run kept 205 experts in VRAM rather than 198, so the two differ by more than the cap.
The GPU averaged about 480 W in the second half of the prefill and reached 80 C, still rising by about 1 C every 30 seconds.
None of the 302 one-second samples showed thermal or power-brake slowdown.
A 1M prefill at 600 W was not tested.

## Room for a 32 GB VM

A process locking 33 GiB of RAM stood in for a smaller win-ci.

| Condition | Decode | Prefill, about 55K new tokens |
|---|---:|---:|
| Baseline | 57.7 tok/s | 2,388 tok/s |
| 33 GiB locked | 57.9 tok/s | 2,274 tok/s |
| 33 GiB locked and 8 busy CPU threads | 56.6 tok/s | 2,274 tok/s |

About 13 GiB stayed available.
The prompts reused filler text whose Engram rows were probably cached, and no VM disk load was present, so a real VM could cost more.

## Artifacts

Configurations, raw outputs, and the test scripts are in `experiments/deepseek_v41_flash_1214_exl3_2.25bpw`.
