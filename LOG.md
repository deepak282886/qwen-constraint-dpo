# Project 1 — post-training Qwen2.5-1.5B-Instruct (QLoRA DPO → GRPO) and serving it with vLLM

## LOG

### 2026-12-09 — repo setup + baseline

**What was run**

```bash
# from <home>\projects\portfolio\p1_posttrain
bash scripts/eval_baseline.sh        # TAG=baseline
```

which executes, unchanged for every later checkpoint:

```bash
$PY -m lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,dtype=bfloat16,trust_remote_code=True \
  --tasks ifeval --apply_chat_template --batch_size 4 --seed 42 \
  --output_path evals/baseline/ifeval --log_samples

$PY -m lm_eval --model hf \
  --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,dtype=bfloat16,trust_remote_code=True \
  --tasks gsm8k --apply_chat_template --batch_size 8 --seed 42 \
  --output_path evals/baseline/gsm8k --log_samples
```

**Why chat template**: the model is an instruct model and the DPO/GRPO stages will train on the same chat
format. Evaluating with `--apply_chat_template` keeps baseline and post-training numbers on the same
prompt distribution. This differs from the 20-example smoke test in `../day0`, which did not use it —
that test was a harness check, not a measurement.

**Result** (run 2026-12-09, commit f798e7b, bf16, greedy, seed 42, chat template):

| Task | n | Metric | Value |
|---|---|---|---|
| IFEval | 541 prompts | prompt_level_strict_acc | 0.3993 ± 0.0211 |
| IFEval | 541 prompts | prompt_level_loose_acc | 0.4473 ± 0.0214 |
| IFEval | 541 prompts | inst_level_strict_acc | 0.5000 |
| IFEval | 541 prompts | inst_level_loose_acc | 0.5468 |
| GSM8K | 1,319 | exact_match, strict-match | 0.3563 ± 0.0132 |
| GSM8K | 1,319 | exact_match, flexible-extract | 0.5754 ± 0.0136 |

Timings: IFEval 45 min wall (541 prompts, ~4.5 s/prompt at batch 4, max_gen_toks 1280);
GSM8K 38 min wall (1,319 items, ~1.45 s/item at batch 8).

**Problems**

1. Every lm-eval start stalls ~5-6 min before the model loads, in state `D`, while `datasets`/`hf_hub`
   re-resolve the dataset and model revision over the network. Measured: 6 min for IFEval, 5 min for GSM8K,
   and a bare `datasets.load_dataset("openai/gsm8k","main")` took 57.7 s for 2.6 MB (~45 KB/s).
   Workaround for later runs: set `HF_HUB_OFFLINE=1` once everything needed is cached. Not changed mid-run
   because the harness must stay identical across baseline and post-training.
2. GSM8K strict-match (0.3563) sits 22 points below flexible-extract (0.5754). Diagnosed from the per-sample
   JSONL (`scripts/inspect_gsm8k_gap2.py`): 289/1,319 (21.9%) outputs are `[invalid]` under strict because
   they never emit `#### <number>` — the chat template changes answer formatting. flexible-extract is
   therefore the primary regression metric; strict is kept as a formatting diagnostic.

**Note on scale**: the project target is +5 to 8 points of IFEval prompt-level strict over baseline.
Baseline is 0.3993, so the target band is roughly 0.45-0.48 (≈25-40 prompts of the 541). With stderr 0.0211,
a 5-point gain is ~2.4 standard errors — outside noise but not by a lot. This is a real constraint on how
convincingly the DPO/GRPO gain can be demonstrated at 1.5B, and it will be reported as measured, not smoothed.


**Notes**

- Python env is shared with `../day0/venv_train` (torch 2.6.0+cu124, transformers 4.57.1, lm-eval 0.4.13).
  A freeze file is committed so the env can be rebuilt; no per-project venv is created to save disk.
- Chosen baseline below is measured, not asserted; nothing has been pushed anywhere.

---

### 2026-12-09/10 — DPO stage (data, training, eval)

At this checkpoint: keep the baseline as measured, set `HF_HUB_OFFLINE=1` for all later
runs, keep GSM8K flexible-extract as the primary regression metric and report strict as well, and do not
start GRPO before reporting.

**What was run**

```bash
python scripts/test_verifier.py                        # 29 assertions, 0 failures
python scripts/build_prompts.py --n 2400 --seed 42
python scripts/gen_pairs.py --n 2400 --bs 32           # 43.0 min
python scripts/train_dpo.py --bs 2 --accum 8 --epochs 2   # 126 steps, 17.3 min
python scripts/merge_adapter.py --adapter models/dpo_adapter --out models/dpo_merged
MODEL=$PWD/models/dpo_merged TAG=dpo HF_HUB_OFFLINE=1 bash scripts/eval_baseline.sh
python scripts/paired_test.py --a evals/baseline/ifeval --b evals/dpo/ifeval
python scripts/compare_runs.py && python scripts/compare_gsm8k.py
```

**Data**

- 2,400 prompts (seed 42): 1,680 Dolly-15k instruction-derived, 720 synthetic template prompts.
- 12 constraint families; 69% single-constraint, 31% two-constraint; unsatisfiable pairs (e.g. `json_keys`
  + `no_commas`) rejected at build time by a retry loop, 6 attempts then fall back to one constraint.
- Decontamination (normalised exact + word 5-gram Jaccard ≥ 0.6) against all 541 IFEval prompts and all
  1,319 GSM8K test questions: **0 removed**, max Jaccard 0.103 (IFEval) / 0.031 (GSM8K).
- Generation: greedy chosen + one T=0.9 sample per prompt, 4-bit NF4, batch 32, 43 min, 0.93 prompts/s.
- 1,003 pairs kept (greedy pass rate 43.6%); 252 rejections (25.1%) are real model failures, 751 (74.9%)
  are controlled violations; chosen/rejected mean 73.2 / 73.7 words (length-matched).

**Training**

QLoRA 4-bit NF4, LoRA r=16 α=32 dropout 0.05 on q/k/v/o/gate/up/down, DPO β=0.1, lr 5e-5 cosine with 5%
warmup, 2 epochs, effective batch 16, max_length 1024, paged AdamW 8-bit, gradient checkpointing, seed 42.
126 steps, 17.3 min, 2.39 GB peak VRAM. Loss 0.686 → 0.130; `rewards/accuracies` 0.39 → 0.99;
`rewards/margins` 0.015 → 1.43 (final logged step). Full curve: `dpo_train_log.json`.

**Result** (same harness, bf16, greedy, seed 42, chat template, `HF_HUB_OFFLINE=1`)

| Task | Metric | Baseline | DPO | Δ | Paired (gain/loss), exact McNemar p |
|---|---|---|---|---|---|
| IFEval | prompt strict | 0.3993 | **0.4677** | +6.84 | 75/38, p=0.0006 |
| IFEval | prompt loose | 0.4473 | **0.5416** | +9.43 | 86/35 |
| IFEval | inst strict | 0.5000 | **0.5671** | +6.71 | — |
| IFEval | inst loose | 0.5468 | **0.6271** | +8.03 | — |
| GSM8K | flexible (primary) | 0.5754 | **0.6065** | +3.11 | 176/135, p=0.023 |
| GSM8K | strict (diagnostic) | 0.3563 | 0.2843 | −7.20 | 150/245, p=2e-06 |

Timings: IFEval 34 min (541 prompts, ~3.7 s/prompt), GSM8K 31 min (1,319 items at batch 8). The
`HF_HUB_OFFLINE=1` switch removed the 5-6 min revision-check stall seen in the baseline run.

**Interpretation, including the bad part**

- The IFEval target (+5 to 8 points prompt-level strict) is met at +6.84, and it is not a verbosity
  artefact: mean IFEval answer length *fell* 179.8 → 165.5 words.
- GSM8K did **not** hold on strict-match: 0.3563 → 0.2843 (−7.2). The cause is formatting, not arithmetic —
  the share of outputs with no parseable `#### <number>` rose 44.7% → 60.3%, while exact-match under the
  pre-registered flexible metric rose 3.1 points and mean answer length rose 72 → 88 words. Training on
  count/format constraints made the model chattier on maths. Reported as a regression, not excused.
- Because flexible improved and strict fell, the honest claim is "instruction-following up ~7 points,
  maths accuracy up ~3 points, answer formatting degraded". A deployment would need a format-safe reward or
  a post-hoc answer extractor; neither is implemented yet.

**Problems**

1. Unsloth could not be installed. Two attempts (`unsloth[cu124-torch260]` from the aliyun mirror) failed
   while unzipping the wheel with `error decoding response body` / `operation timed out`. Not a version
   conflict — a transport failure on a large wheel. Fell back to TRL 1.19 + PEFT 0.22 + bitsandbytes 0.50.2,
   which is the same 4-bit QLoRA + DPO objective without Unsloth's kernels. Recorded as a deviation from the
   brief's tool list.
2. uv venvs ship without `setuptools`, and TRL imports it → `ModuleNotFoundError` on `from trl import
   DPOTrainer`. Installed `setuptools wheel` into `venv_ft` (same fix as the vLLM venv on Day 0).
3. The first pilot (48 prompts) produced only 19 pairs and 1 real model failure; the sampled answer usually
   also passes when the greedy answer passes. That is why the design leans on controlled violations and why
   the limitation is documented above.
4. Two shell commands died on `$PATH`/`$(...)` expansion across the Windows→WSL `bash -c` hop (Windows PATH
   contains `Program Files (x86)`). All WSL work now goes through `.sh` files; worth keeping.

---

### 2026-12-10 — GRPO stage (option (a), reward exactly as specified)

Design choice: option (a) — verifier reward plus a small runaway-length penalty, nothing else. No Unsloth
retry. Same harness for evaluation.

**What was run**

```bash
python scripts/train_grpo.py --bs 4 --accum 4 --gens 4 --max-steps 60 --limit 1200   # 28.6 min
python scripts/merge_adapter.py --base models/dpo_merged --adapter models/grpo_adapter --out models/grpo_merged
MODEL=$PWD/models/grpo_merged TAG=grpo HF_HUB_OFFLINE=1 bash scripts/eval_baseline.sh
python scripts/reward_hacking_check.py --model models/dpo_merged  --tag dpo
python scripts/reward_hacking_check.py --model models/grpo_merged --tag grpo
python scripts/compare_three.py
```

**Setup**: start from `models/dpo_merged`; reference for KL = same model with adapter disabled; reward
= 1.0 if all constraints pass else 0.0, −0.1 if the completion exceeds 448 tokens; 4 generations per prompt,
cap 512, T=0.9, β=0.04, lr 1e-5, LoRA r=16, 60 steps over 240 prompts (960 completions), peak VRAM 2.68 GB.

**Training signal (measured, not asserted)**

| | first 10 steps | last 10 steps | overall |
|---|---|---|---|
| reward mean | 0.668 | 0.554 | 0.563 |
| KL | 0.00126 | 0.00264 | max 0.01497 |
| completion length (tokens) | 93.7 | 94.5 | 85.7 |

30% of steps had `frac_reward_zero_std == 1` (all four generations scored identically → no gradient).

**Result** (same harness)

| Task | Metric | Baseline | DPO | GRPO | DPO→GRPO paired | p |
|---|---|---|---|---|---|---|
| IFEval | prompt strict | 0.3993 | 0.4677 | 0.4584 | 17 gained / 22 lost | 0.52 |
| IFEval | prompt loose | 0.4473 | 0.5416 | 0.5305 | 17 / 23 | 0.43 |
| IFEval | inst strict | 0.5000 | 0.5671 | 0.5552 | — | — |
| IFEval | inst loose | 0.5468 | 0.6271 | 0.6151 | — | — |
| GSM8K | flexible | 0.5754 | 0.6065 | 0.5982 | 37 / 48 | 0.28 |
| GSM8K | strict | 0.3563 | 0.2843 | 0.2926 | 49 / 38 | 0.28 |
| IFEval | mean tokens | 257.3 | 243.9 | 241.1 | — | — |
| GSM8K | mean tokens | 136.3 | 155.1 | 155.2 | — | — |

**Conclusion: GRPO did not improve anything.** Both deltas from DPO are inside noise and both are negative.
The training reward never rose, which is consistent with the eval. Baseline→GRPO is still +5.9 prompt-strict
(p = 0.0029) but that is entirely the DPO gain carried forward.

**Reward-hacking check (50 held-out prompts, ids 2350–2399, greedy)**

DPO 18/50 pass (36%), mean 66.5 words → GRPO 20/50 (40%), mean 68.5 words. Reading all 50
(`reward_check_grpo.txt`): two failure modes worth naming. Vacuous passes — 3 of 20 are under 25 words, e.g.
`Place: Rhode Island, New Jersey, New York  Thing: cup, watch, tv` for a prompt that only constrained length.
Padding — one PASS repeats "I hope this helps." three times with thank-you filler to satisfy `ends_with`.
No length explosion (mean length essentially unchanged).

**Problems**

1. `GRPOConfig` in TRL 1.19 has no `max_prompt_length`; removed it after the first `TypeError`.
2. Rollout is the bottleneck: 8 gradient-accumulation micro-batches cost 78 s/step, so the run was rescaled to
   `--accum 4` (≈28 s/step) and a 60-step budget. That budget is the direct cause of the null result and is
   recorded rather than hidden.
3. `merge_adapter.py` originally merged only into the original base; added `--base` so the GRPO adapter merges
   onto the DPO model it was trained on. A merge into the wrong base would have silently produced garbage.

---

### 2026-12-10 — Stage 1 housekeeping (autonomous block)

**1. GSM8K regression check, explicitly.** Baseline flexible 0.5754, DPO flexible 0.6065 → DPO is **+3.11
points above** the baseline, i.e. inside the "no more than 1 point drop" requirement with room to spare. It
did not drop at all. Command: `MODEL=$PWD/models/dpo_merged TAG=dpo HF_HUB_OFFLINE=1 bash scripts/eval_baseline.sh`.
Strict-match did drop (0.3563 → 0.2843, −7.20) and is reported alongside every flexible number.

**2. README results table** now carries baseline / DPO / GRPO with IFEval strict+loose at prompt and
instruction level, GSM8K flexible+strict, and mean completion length in tokens for both benchmarks.

**3. GRPO attempt 1 negative-result section** added: reward curve 0.668 → 0.554 over 60 steps, KL 0.0013 →
0.0026, `frac_reward_zero_std` 0.73 (73% of completions carried no advantage), 18 of 60 steps with a completely
flat generation group, and an explicit statement of what differed from the initial design (step budget only).

**4. Reward-hacking check on the DPO model**, 50 held-out prompts (ids 2350–2399), greedy:
```bash
python scripts/reward_hacking_check.py --model Qwen/Qwen2.5-1.5B-Instruct --tag base
python scripts/reward_hacking_check.py --model models/dpo_merged --tag dpo
python scripts/reward_hacking_check.py --model models/grpo_merged --tag grpo
```

| Model | pass | mean words |
|---|---|---|
| base | 19/50 | 94.3 |
| DPO | 18/50 | 66.5 |
| GRPO | 20/50 | 68.5 |

Mean length before/after: 94.3 → 66.5 words on this slice (−29%); 257.3 → 243.9 tokens on IFEval (−5%).
Five representative completions and the failure-type histogram are in the README. The honest flag: on this
50-prompt slice DPO does not improve the pass rate, so the IFEval gain is either too small to see at n=50 or
specific to IFEval-style prompts. Recorded as an open question.

---

### 2026-12-10 — Stage 2 serving benchmark

**Quantization path.** AWQ attempted with `llmcompressor` (pure-torch AWQ, no nvcc on this host — the
classic `autoawq` route compiles CUDA kernels and there is no CUDA toolkit in WSL). Three runs:
attempt 1 failed on `processing_class` (the API wants `tokenizer=`), attempt 2 failed because `oneshot`
needs a `datasets.Dataset` not a list, attempt 3 succeeded. Those were API-shape fixes, not repeats.

```bash
python scripts/quantize_awq.py --model models/dpo_merged --out models/dpo_awq   # venv_q
```
Result: compressed-tensors W4A16 checkpoint, **1.07 GB** (vs 2.89 GiB fp16), 128 Dolly calibration samples.

**Benchmark.** One GPU job at a time, 8 fixed prompts, 128 output tokens, greedy, 3 reps per cell.

```bash
bash scripts/bench_serving.sh $PWD/models/dpo_merged dpo-fp16 fp16
bash scripts/bench_serving.sh $PWD/models/dpo_awq    dpo-awq  awq
python scripts/bench_hf.py --model models/dpo_merged --out evals/serving/hf_dpo.json
```

| C | HF tok/s | HF p50 | HF p99 | FP16 tok/s | FP16 p50/p99 | AWQ tok/s | AWQ p50/p99 |
|---|---|---|---|---|---|---|---|
| 1 | 37.4 | 3330 ms | 3366 ms | 67.1 | 1905/1916 | 133.9 | 940/1000 |
| 4 | 36.2 | 9952 ms | 15543 ms | 253.6 | 1980/1994 | 511.5 | 962/977 |
| 16 | 37.9 | 30051 ms | 54357 ms | 946.0 | 2130/2158 | 1819.4 | 1093/1107 |

Speedups vs HF: FP16 1.79× / 7.00× / 24.96×; AWQ 3.58× / 14.13× / 48.01×. **The 2× goal fails only for
FP16 at concurrency 1 (1.79×)** — one request cannot be batched. Peak VRAM: HF 3.02 GB;
vLLM 7043 MiB (FP16) / 7077 MiB (AWQ) at 0.85 utilisation (mostly KV cache); weights 2.89 vs 1.11 GiB.

**Quality retention** (IFEval, same task/seed/template, vLLM backend for both):

```bash
bash scripts/eval_vllm_backend.sh
```
FP16 vLLM 0.4658 prompt-strict, AWQ vLLM 0.4492 → **−1.66 points**. FP16 measured on the HF backend is
0.4677, so the two backends agree within 0.2 points and the quantization delta is real, not a backend artefact.

**Problems**

1. `venv_eval` on `/mnt/c` was unusable: `cp -al` failed on the `lib64` symlink, and `rm -rf` of a multi-GB
   venv returned "Directory not empty" for minutes. Moved the eval venv to WSL ext4 (`/root/venvs/eval`).
   Venvs are gitignored environment, not project data.
2. First vLLM-backed IFEval run used `--batch_size 4`; lm-eval then issues requests nearly serially and it was
   still on prompt ~200 after 15 min. Restarted with `--batch_size 64`; both models finished in ~7 min total.
3. GGUF: `convert_hf_to_gguf.py` needs `gguf`/`sentencepiece`, installed with `pip -m` inside a uv venv that has
   no pip, so it failed silently; fixed with `uv pip install`. Separately, this llama.cpp build's `llama-cli`
   produced zero output with `-p`, for both an /mnt/c and an ext4 copy — `llama-completion` works and is what
   the GGUF smoke test uses.

---

### 2026-12-10 (night) — Stage A: close Project 1

**GRPO attempt 2 measured** (200 steps, 8 generations, lr 5e-6, 46.9 min, peak VRAM 3.62 GB, from
`models/dpo_merged`):

| | IFEval strict | loose | inst strict | inst loose | GSM8K flexible | strict | mean tokens |
|---|---|---|---|---|---|---|---|
| DPO | 0.4677 | 0.5416 | 0.5671 | 0.6271 | 0.6065 | 0.2843 | 243.9 |
| GRPO-2 | 0.4677 | 0.5305 | 0.5600 | 0.6151 | 0.6027 | 0.2926 | 247.3 |

Paired DPO→GRPO-2 on IFEval prompt-strict: **22 gained / 22 lost, p = 1.00** — an exact tie. GSM8K flexible
39 gained / 44 lost, p = 0.66. Commands: `MODEL=$PWD/models/grpo2_merged TAG=grpo2 HF_HUB_OFFLINE=1 bash
scripts/eval_baseline.sh`, `python scripts/paired_test.py --a evals/dpo/ifeval --b evals/grpo2/ifeval`.

Training signal: reward **fell** 0.725 → 0.260 across the run, `frac_reward_zero_std` 0.63, **126 of 200 steps
had a completely flat generation group**, KL 0.0008 → 0.0030, entropy dipped to 0.03. Lower LR and 8 generations
did not fix the saturation problem, and greedy IFEval is unchanged — the policy's sampling distribution moved
without its greedy behaviour improving.

**Decision**: DPO stays the shipped model. Both GRPO attempts are consolidated into one negative-results
section in the README with the reward curves, the flat-group counts and the diagnosis (binary reward on a
saturated policy; prompt filtering for mixed-outcome items or a dense reward is the untested next step).

**Docs**: README table now carries baseline / DPO / GRPO-1 / GRPO-2, including the GRPO-2 rows.

### 2026-12-11 — publication, and a correction to what was public

**Pushed:** https://github.com/deepak282886/qwen-constraint-dpo (public).

**Problem found at the pre-push scan.** The repo had already been pushed earlier with lm-eval *per-sample*
dumps committed — 10 files, 56 MB — which embed IFEval and GSM8K prompt text, i.e. benchmark test data. That
breaks the "no benchmark test data in a repo" rule, and the GSM8K dumps were also over 2 MB each. Two one-off
sanitizer scripts also hardcoded the home directory.

**What was done.** The dumps were **moved** (not deleted) to `<home>\projects\portfolio\_p1_eval_dumps\`,
the two scripts moved alongside them, and absolute host paths in the retained logs rewritten to
`<repo>`/`<home>` placeholders. `git filter-branch` could not run under MSYS (it rewrote paths to `/c/...` and
failed), so the public history was replaced with one squashed commit; the per-stage history is preserved
locally on branch `archive/full-history`.

**Known limitation:** the old commit `a28ff37` may stay fetchable on GitHub by SHA until it is
garbage-collected. Purging it means deleting and recreating the repository.

**Checkpoint:** Project 1 complete and public; model upload still blocked on Hugging Face credentials.

### 2026-12-12 — audit pass (README vs raw logs)

- Re-read every headline number in the README against the lm-eval `results_*.json` files under `evals/`.
  Baseline / DPO / GRPO-1 / GRPO-2 all match exactly (IFEval 0.3993 / 0.4677 / 0.4584 / 0.4677 prompt-strict;
  GSM8K flexible 0.5754 / 0.6065 / 0.5982 / 0.6027).
- **Correction.** The GRPO-1 row "steps where every generation scored the same" said `1 / 60`. Counted from
  `grpo_train_log.json` (rows where `frac_reward_zero_std == 1.0`) it is **18 / 60**, i.e. 30% — which is where
  the "30% of steps" phrase in the prose came from. Both are now consistent; the earlier LOG note that called
  1/60 the correct figure was wrong and is corrected here.
- **Privacy scrub.** lm-eval writes the model's absolute path into `model_name_sanitized`, so committed
  `results_*.json` and run logs carried `__mnt__c__Users__<user>__projects__...`. All 21 affected tracked files
  now use `<repo>` / `__repo__`. Result values are unchanged (verified by reloading every JSON after the edit).





### 2026-12-12 — Hugging Face release

**Published:** https://huggingface.co/Deepakyadav28/qwen2.5-1.5b-dpo-constraints (public).

The Hub token was created by `hf auth login` for root in WSL (mode 600). The token was never
printed, copied or committed; `upload_model.py` now falls back to `huggingface_hub.get_token()` when
`HF_TOKEN` is unset, so the documented one-command path works after `hf auth login`.

Dry run first (`results/hf_upload_dryrun_2026-12-12.log`): all 10 planned files present, 5.2 GB total.
Then the real run (`results/hf_upload_2026-12-12.log`): 10 files uploaded at ~7.7 MB/s, ~11 min.

Verified after upload, over the public API and unauthenticated HEAD requests:
- `api/models/Deepakyadav28/qwen2.5-1.5b-dpo-constraints` reports `private: false`, 11 files, and the card's
  tags (dpo, qlora, ifeval, grpo, awq, gguf, apache-2.0, base_model Qwen/Qwen2.5-1.5B-Instruct).
- `dpo_merged/model.safetensors` 3,087.5 MB, `dpo_awq/model.safetensors` 1,147.8 MB,
  `dpo_q4_k_m.gguf` 986.0 MB — all HTTP 200 with content-lengths equal to the local files.
- The Hub page renders the model card: IFEval table, the GRPO negative result and the limitations section are
  all present in the page text.

**Card corrections made before upload:** GGUF and AWQ sizes were given in GiB labelled as GB (now "987 MB
(941 MiB)" and "1.15 GB (1.07 GiB)"), and the Reproduce section claimed per-sample JSONL was in the repo —
it was moved out on 2026-12-11 to avoid redistributing benchmark text, so the card now says so and points at
the GitHub repo instead.

**README** now carries the model URL.
