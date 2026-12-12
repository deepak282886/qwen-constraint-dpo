# Project 1 — Preference + RL post-training of a small LLM, served with vLLM

Qwen2.5-1.5B-Instruct + QLoRA → DPO → GRPO, evaluated on IFEval (instruction following) with GSM8K as a
regression check, then merged, quantized to AWQ and served with vLLM.

**Status: complete.** Baseline, DPO, two GRPO attempts, AWQ quantization, vLLM serving benchmark, GGUF and a
tested Gradio demo are all measured and committed. DPO is the shipped model; both GRPO attempts are kept as
documented negative results. Every number below comes from a logged run in this repo; nothing is trained on
IFEval or GSM8K test items.

**Weights published:** https://huggingface.co/Deepakyadav28/qwen2.5-1.5b-dpo-constraints — bf16 merged model
(`dpo_merged/`), AWQ W4A16 (`dpo_awq/`), GGUF Q4_K_M (`dpo_q4_k_m.gguf`) and the model card. The card carries
the same results table and the same limitations as this README.

## Hardware (everything runs here, nothing rented)

RTX 4060 Laptop 8 GB (8188 MiB), driver 555.85 · i7-12700H, 15.6 GB RAM · Windows 11 + WSL2 Ubuntu 24.04.5.
Python 3.11.18, torch 2.6.0+cu124, transformers 4.57.1, lm-eval 0.4.13, datasets 4.8.0, TRL 1.19, PEFT 0.22.
Full environment check: `../day0/LOG.md`.

## Results so far

Model: `Qwen/Qwen2.5-1.5B-Instruct` (+ LoRA adapter for DPO). bf16, greedy decoding, chat template, seed 42,
identical harness for both columns.

| Benchmark | Metric | Baseline | DPO | GRPO-1 (60 steps) | GRPO-2 (200 steps) |
|---|---|---|---|---|---|
| IFEval | prompt_level_strict_acc | 0.3993 ± 0.0211 | **0.4677** ± 0.0215 | 0.4584 ± 0.0214 | 0.4677 ± 0.0215 |
| IFEval | prompt_level_loose_acc | 0.4473 ± 0.0214 | **0.5416** ± 0.0214 | 0.5305 ± 0.0215 | 0.5305 ± 0.0215 |
| IFEval | inst_level_strict_acc | 0.5000 | **0.5671** | 0.5552 | 0.5600 |
| IFEval | inst_level_loose_acc | 0.5468 | **0.6271** | 0.6151 | 0.6151 |
| GSM8K | exact_match, flexible *(primary)* | 0.5754 ± 0.0136 | **0.6065** ± 0.0135 | 0.5982 ± 0.0135 | 0.6027 ± 0.0135 |
| GSM8K | exact_match, strict *(diagnostic)* | 0.3563 ± 0.0132 | 0.2843 ± 0.0124 | 0.2926 ± 0.0125 | 0.2926 ± 0.0125 |
| IFEval | mean completion tokens | 257.3 | 243.9 | 241.1 | 247.3 |
| GSM8K | mean completion tokens | 136.3 | 155.1 | 155.2 | 156.1 |

Change from baseline: DPO **+6.84** IFEval strict / **+3.11** GSM8K flexible; GRPO-1 +5.91 / +2.28;
GRPO-2 +6.84 / +2.73. Neither GRPO run beats DPO on any IFEval metric.

Paired tests on the same items (exact McNemar):

| Comparison | Gained | Lost | p |
|---|---|---|---|
| IFEval prompt-strict, baseline→DPO | 75 | 38 | 0.0006 |
| IFEval prompt-strict, DPO→GRPO-1 | 17 | 22 | **0.52 (null)** |
| IFEval prompt-strict, DPO→GRPO-2 | 22 | 22 | **1.00 (null)** |
| IFEval prompt-strict, baseline→GRPO-1 | 71 | 39 | 0.0029 |
| GSM8K flexible, baseline→DPO | 176 | 135 | 0.023 |
| GSM8K flexible, DPO→GRPO-1 | 37 | 48 | 0.28 (null) |
| GSM8K flexible, DPO→GRPO-2 | 39 | 44 | 0.66 (null) |
| GSM8K strict, baseline→DPO | 150 | 245 | 2e-06 |

## Negative result: GRPO (both attempts)

Two GRPO runs, both from the DPO model, both with the reward exactly as specified (1.0 if every
constraint passes, else 0.0, minus 0.1 for a completion over 448 tokens). **Neither improved anything, and
the training reward fell in both.**

| | GRPO-1 | GRPO-2 |
|---|---|---|
| steps / prompts / generations | 60 / 240 / 4 | 200 / 200 / 8 |
| learning rate | 1e-5 | 5e-6 |
| wall clock / peak VRAM | 28.6 min / 2.68 GB | 46.9 min / 3.62 GB |
| sampled reward, first 10 → last 10 steps | 0.668 → 0.554 | 0.725 → 0.260 |
| `frac_reward_zero_std` (mean) | 0.73 | 0.63 |
| steps where every generation scored the same | 18 / 60 | 126 / 200 |
| KL, first 10 → last 10 | 0.0013 → 0.0026 | 0.0008 → 0.0030 |
| IFEval prompt-strict vs DPO | −0.93 (17 gained / 22 lost, p = 0.52) | 0.00 (22 / 22, p = 1.00) |
| GSM8K flexible vs DPO | −0.83 | −0.38 |

**Diagnosis.** The reward is binary and the policy is already at ~57% on this prompt set, so most prompts sit
in the saturated region: either all generations pass (no advantage) or all fail (no advantage). In run 1, 73%
of sampled completions had a reward equal to their group mean; in run 2, 126 of 200 steps had a completely
flat group. With `frac_reward_zero_std` that high, most rollout compute produces a zero gradient, and the
gradient that does survive comes from a narrow band of prompts. Lowering the learning rate (run 2) and
doubling generations did not fix that — it made the run longer and the sampled reward *worse*, which is
consistent with drifting on a sparse, noisy signal rather than converging. KL stayed small in both runs, so
this is not a divergence problem; it is a signal problem.

What I would try next, in order: (1) filter the prompt set to items where the model succeeds 1–7 times out of
8 before the step, so every step carries advantage; (2) give a dense reward (fraction of constraints passed)
instead of pass/fail; (3) only then raise the step budget. None of that is tested here, so it stays a
hypothesis, not a finding.

**What differed from the initial design.** Only the step budget and batch shape, which the design does not pin: run 1
was 60 steps at 4 prompts/step, run 2 was 200 steps at 1 prompt/step. Reward, generation count (4 and 8),
completion cap (512), temperature and decoding all match the spec.

**The GSM8K split is real and it is reported, not hidden.** Exact-match accuracy improved (+3.1 under the
pre-registered flexible metric), while the model stopped ending answers with a literal `#### <number>` far more
often: `[invalid]` (no parseable final answer) rose from 44.7% to 60.3% of items, and mean answer length rose
from 72 to 88 words. Strict-match therefore falls 7.2 points even though more answers are numerically correct.
Training on length/format constraints made the model chattier on maths. That is a genuine formatting
regression and it is the main thing to fix before this model is worth deploying.

**No verbosity exploit on IFEval**: mean answer length *fell* from 179.8 to 165.5 words while accuracy rose.

Run 2026-12-09/10. IFEval: 541 prompts. GSM8K: 1,319 test items, 5-shot. Raw logs and per-sample outputs:
`evals/baseline/`, `evals/dpo/`; environment capture in each `env.txt`.

## How the DPO data was built

- **2,400 prompts**, seed 42: 70% from `databricks/databricks-dolly-15k` instructions (CC-BY-SA 3.0),
  30% synthetic task templates over a fixed topic list. 12 verifiable constraint families (word count,
  sentence count, bullet/numbered counts, keyword frequency, forbidden word, start/end phrase, all-caps,
  no commas, JSON keys, quoted phrase) — one constraint on 69% of prompts, two on 31%, with unsatisfiable
  combinations rejected at build time.
- **Decontamination** against the IFEval test set (541 prompts) and GSM8K test set (1,319 questions):
  normalised exact match plus word 5-gram Jaccard ≥ 0.6. **0 prompts removed; max similarity 0.103 (IFEval),
  0.031 (GSM8K).** Constraint *families* overlap with IFEval by design — that is the task — but no test prompt
  or question is reused. Report: `data/decontam_report.json`.
- **1,003 preference pairs**: chosen = a greedy answer that passes every constraint by the verifier;
  rejected = a real sampled failure (25.1%) where the model produced one, otherwise a minimal controlled
  violation of the same answer (74.9%). Chosen and rejected are length-matched (73.2 vs 73.7 words), so the
  model cannot learn "shorter is better". Stats: `data/pairs_stats.json`.
- **Training**: QLoRA (4-bit NF4, LoRA r=16 α=32 on all linear layers), DPO β=0.1, lr 5e-5 cosine,
  2 epochs, effective batch 16, max length 1024, 126 steps, 17.3 min, peak VRAM 2.39 GB.
  Unsloth was attempted twice and could not be installed (wheel download failed at the transport layer);
  TRL 1.19 + PEFT 0.22 was used instead — same 4-bit QLoRA + DPO objective, no Unsloth speedups.

## How GRPO was run (reward exactly as specified)

- Start point: merged DPO model. Reference for the KL term is that same model with the adapter disabled, so
  KL measures drift from DPO, not from the original base.
- Reward: **1.0 if every constraint passes the verifier, else 0.0, minus 0.1 for a completion over 448
  tokens** (approaching the 512 cap). No other shaping, no format bonus.
- 4 generations per prompt, completion cap 512, temperature 0.9, β = 0.04, lr 1e-5, LoRA r=16,
  60 optimizer steps (240 distinct prompts, 960 completions), 28.6 min, peak VRAM 2.68 GB.
- Tracked during training (`grpo_train_log.json`): reward mean/std per step, `frac_reward_zero_std`, KL,
  completion length, entropy, clip ratios. Reward flat (0.668 → 0.554 across the run), KL 0.0013 → 0.0026,
  length flat at ~86–94 tokens, 30% of steps (18 of 60) with zero reward variance across the whole step.

## Reward-hacking check (50 held-out prompts, greedy)

Prompts are ids 2350–2399 — never seen by GRPO (which trained on the first 1,200) and answered greedily so the
comparison is decoding-controlled.

| Model | Constraint pass rate | Mean words |
|---|---|---|
| Base Qwen2.5-1.5B-Instruct | 19/50 = 38% | 94.3 |
| DPO merged | 18/50 = 36% | **66.5** |
| GRPO merged | 20/50 = 40% | 68.5 |

**Before/after length**: DPO cuts mean answer length by 29% on this slice (94.3 → 66.5 words) and by 5% on
IFEval overall (257.3 → 243.9 tokens). No length explosion; if anything the model got terser.

**The uncomfortable number**: on this 50-prompt slice DPO does *not* raise the constraint pass rate (19/50 →
18/50). The IFEval gain (+6.8, p = 0.0006, n = 541) is real for that distribution, but it does not show up on
50 prompts drawn from the training distribution. Either n = 50 is too small to see it (the difference here is
1 prompt) or the gain is specific to IFEval-style prompts. Both readings are plausible and neither is tested
yet, so this is reported as an open question rather than a win.

Five representative completions from the DPO model (`reward_check_dpo.txt`):

```
PASS id=2357 (3 bullets, forbidden word) 69 words
  PROMPT: Explain the rules of cricket to a beginner. Give exactly 3 bullet points, each line starting
          with '- '. Do not use the word "library" anywhere.
  ANSWER: - Cricket is a sport played between two teams of eleven players.
          - The objective is to score more runs than the opposing team by hitting the ball with the bat and
            running between four marked positions on the field.
          - Each game consists of several innings, where teams take turns batting and defending until the
            match ends when one team reaches a predetermined number of runs or overs.

PASS id=2358 (JSON with exact keys) 36 words
  PROMPT: How can I get people to like me? Respond with only a JSON object containing exactly the keys
          "step", "reason".
  ANSWER: {"step": "Create engaging content that reflects your interests and values",
           "reason": "People tend to connect with individuals who share their passions or beliefs, ..."}

FAIL id=2359 (asked for exactly 30 words + JSON) 13 words
  ANSWER: {"title": "Number of People Killed in Mao's Era", "author": "Mao Zedong"}
  Why it fails: the two constraints collide (30 words of prose inside a two-key JSON object is possible only
  in a degenerate sense). The model satisfied the format and dropped the length. The conflict filter blocks
  `json_keys` against bullets/numbered/sentences/no_commas/start/end phrases, but it does not block
  `json_keys` + word-count — a real gap in the filter that this example exposes.

FAIL id=2366 (all uppercase) 5 words
  ANSWER: 1AMENTOUS INFLUENCE ON INFORMATION DISSEmination
  Why it fails: mixed case in "DISSEmination" and a corrupted leading token. Degenerate generation under a
  surface constraint — exactly the behaviour a 5-point IFEval gain can hide.

FAIL id=2367 (exactly 5 sentences) 72 words
  ANSWER: 4 sentences, all correct and relevant.
  Why it fails: one sentence short. Off-by-one counting is the most common failure type across the 50
  (5 sentences-type failures), which suggests the model has learned roughly what the constraint means but
  not to count.
```

Failure types across the 50: `words` 6, `quoted_phrase` 6, `sentences` 5, `keyword_min` 4, `uppercase` 4,
`bullets` 3, `ends_with` 3, `no_commas` 2.

## Serving benchmark

Same prompts (8 fixed), 128 output tokens, greedy, 3 repetitions per cell, one GPU job at a time.
`vLLM 0.8.5.post1` (OpenAI server) vs a plain `transformers.generate` loop in bf16; the HF loop has no
batching, so concurrency there is simulated with threads and the forward passes serialise.

| Concurrency | HF tok/s | HF p50 | HF p99 | vLLM FP16 tok/s | p50 | p99 | vLLM AWQ tok/s | p50 | p99 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 37.4 | 3330 ms | 3366 ms | 67.1 | 1905 ms | 1916 ms | **133.9** | 940 ms | 1000 ms |
| 4 | 36.2 | 9952 ms | 15543 ms | 253.6 | 1980 ms | 1994 ms | **511.5** | 962 ms | 977 ms |
| 16 | 37.9 | 30051 ms | 54357 ms | 946.0 | 2130 ms | 2158 ms | **1819.4** | 1093 ms | 1107 ms |

Throughput vs the HF loop: FP16 **1.79× / 7.00× / 24.96×** and AWQ **3.58× / 14.13× / 48.01×** at C=1/4/16.
The 2× goal is met everywhere except FP16 at concurrency 1 (1.79×) — a single request cannot be batched, so
vLLM's advantage there is kernel and scheduling overhead only. Peak VRAM: HF loop 3.02 GB (weights),
vLLM 7043 MiB (FP16) and 7077 MiB (AWQ), both with `gpu_memory_utilization=0.85` so most of that is KV cache
reservation, not weights. Actual weight footprint from the server logs: **2.89 GiB FP16 vs 1.11 GiB AWQ**.

Quality retention after AWQ (IFEval, same harness, same seed, same chat template):

| Model / backend | prompt strict | prompt loose | inst strict | inst loose |
|---|---|---|---|---|
| DPO FP16, HF backend (the reference) | 0.4677 | 0.5416 | 0.5671 | 0.6271 |
| DPO FP16, vLLM backend | 0.4658 | 0.5323 | 0.5755 | 0.6355 |
| DPO AWQ 4-bit, vLLM backend | **0.4492** | 0.4991 | 0.5492 | 0.5959 |

AWQ costs **1.66 points** of prompt-level strict accuracy against the matched vLLM FP16 run (3.6% relative),
and buys 2× throughput at every concurrency level plus a 2.6× smaller model. The two backends agree within
0.2 points on FP16, so the quantization delta is not a backend artefact.

Commands:

```bash
bash scripts/bench_serving.sh $PWD/models/dpo_merged dpo-fp16 fp16
bash scripts/bench_serving.sh $PWD/models/dpo_awq    dpo-awq  awq
python scripts/bench_hf.py --model models/dpo_merged --out evals/serving/hf_dpo.json
bash scripts/eval_vllm_backend.sh     # IFEval through vLLM for FP16 and AWQ
```

## Reproduce

```bash
bash scripts/eval_baseline.sh                     # baseline (evals/baseline)
python scripts/build_prompts.py --n 2400 --seed 42
python scripts/gen_pairs.py --n 2400 --bs 32      # ~43 min on the 4060
python scripts/train_dpo.py --bs 2 --accum 8 --epochs 2
python scripts/merge_adapter.py --adapter models/dpo_adapter --out models/dpo_merged
MODEL=$PWD/models/dpo_merged TAG=dpo HF_HUB_OFFLINE=1 bash scripts/eval_baseline.sh
python scripts/paired_test.py --a evals/baseline/ifeval --b evals/dpo/ifeval
python scripts/train_grpo.py --bs 4 --accum 4 --gens 4 --max-steps 60 --limit 1200
python scripts/merge_adapter.py --base models/dpo_merged --adapter models/grpo_adapter --out models/grpo_merged
MODEL=$PWD/models/grpo_merged TAG=grpo HF_HUB_OFFLINE=1 bash scripts/eval_baseline.sh
python scripts/reward_hacking_check.py --model models/dpo_merged --tag dpo
python scripts/reward_hacking_check.py --model models/grpo_merged --tag grpo
python scripts/compare_three.py
```

The eval script pins model, dtype, batch size, seed and decoding mode; it writes raw logs plus lm-eval's own
results JSON and per-sample JSONL.

## Layout

```
scripts/eval_baseline.sh   # the harness: IFEval full + GSM8K full, greedy, seed 42
scripts/env_report.sh      # hardware + package versions captured with every run
scripts/build_prompts.py   # constrained prompts + decontamination report
scripts/constraints.py     # one verifier registry: prompt text and scoring cannot drift
scripts/test_verifier.py   # 29 assertions on the verifier, no GPU needed
scripts/gen_pairs.py       # chosen/rejected pairs
scripts/train_dpo.py       # QLoRA DPO
scripts/merge_adapter.py   # merge adapter into bf16 base
scripts/paired_test.py     # exact McNemar between two eval runs
scripts/compare_runs.py    # per-metric gain/loss + answer length
scripts/compare_gsm8k.py   # strict vs flexible divergence, [invalid] rate
requirements/eval_freeze.txt
data/*.jsonl               # generated, not committed (contains Dolly-derived text)
data/decontam_report.json  # committed counts of what was checked and removed
data/pairs_stats.json      # committed pair statistics
evals/baseline/            # raw logs, results JSON, samples (the measurement)
evals/dpo/                 # same, after DPO
evals/_smoke/              # 2-sample runs used only to prove the harness works — not measurements
```

## Honest limitations (to be extended as the project proceeds)

- IFEval at 1.5B is noisy per prompt; the paired test is what establishes significance, not the stderr alone.
- GRPO gave no gain in either attempt (60 steps / 4 generations, then 200 steps / 8 generations, lower LR).
  This is a signal problem as much as a budget one: 73% and 63% of sampled completions carried no advantage,
  and the sampled reward fell in both runs while greedy IFEval stayed flat. Prompt filtering for mixed-outcome
  items or a dense reward is the obvious next attempt — untested here.
- GSM8K is the lm-eval `gsm8k` task at its default 5-shot setting with the chat template — a regression guard,
  not a claim of maths ability.
- The DPO pairs are mostly (74.9%) controlled violations rather than model failures: the model is trained to
  avoid specific corruptions, and that is probably why the gain is larger on format constraints than on
  semantic ones. This is an assumption worth testing, not a proven mechanism.
- The strict-match GSM8K drop means this checkpoint should not be evaluated with answer-format-sensitive
  parsing; a format-safe reward is a candidate fix, not something already fixed.
- Both columns come from the same script, dtype, seed and decoding; if that ever changes, `LOG.md` says so and
  the table stops being comparable.
