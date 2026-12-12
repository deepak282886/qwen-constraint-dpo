---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
datasets:
  - databricks/databricks-dolly-15k
language:
  - en
library_name: peft
pipeline_tag: text-generation
tags:
  - dpo
  - qlora
  - instruction-following
  - ifeval
  - grpo
  - awq
  - gguf
---

# Qwen2.5-1.5B-Instruct · QLoRA DPO for verifiable instruction following

A 1.5B instruction-following model fine-tuned with QLoRA DPO on **verifiable constraints** — word and
sentence counts, bullet and list counts, keyword frequency, forbidden words, required prefixes/suffixes,
uppercase-only, no-comma, JSON-only, quoted phrases.

Measured on the IFEval test split with lm-evaluation-harness, greedy decoding, chat template, seed 42:

| Model | IFEval prompt strict | prompt loose | inst strict | inst loose | GSM8K flexible | GSM8K strict |
|---|---|---|---|---|---|---|
| base Qwen2.5-1.5B-Instruct | 0.3993 | 0.4473 | 0.5000 | 0.5468 | 0.5754 | 0.3563 |
| **this model (DPO)** | **0.4677** | **0.5416** | **0.5671** | **0.6271** | **0.6065** | 0.2843 |
| + GRPO attempt (not shipped) | 0.4584 | 0.5305 | 0.5552 | 0.6151 | 0.5982 | 0.2926 |

Paired exact McNemar on the same 541 prompts: DPO vs base **+6.84 points, 75 gained / 38 lost, p = 0.0006**.
GSM8K flexible improved +3.11 (p = 0.023); mean IFEval answer length fell 257 → 244 tokens, so the gain is
not verbosity.

## What is in this release

| File | What it is |
|---|---|
| `dpo_merged/` | full bf16 merged weights of the DPO model (recommended for vLLM) |
| `dpo_q4_k_m.gguf` | Q4_K_M GGUF for llama.cpp / CPU, 987 MB (941 MiB) |
| `dpo_awq/` | AWQ W4A16 compressed-tensors checkpoint for vLLM, 1.15 GB (1.07 GiB) |

AWQ costs 1.66 points of IFEval prompt-strict against fp16 (0.4658 → 0.4492 measured on the same vLLM
backend) and roughly doubles throughput at every concurrency level tested.

## Training data

- 2,400 prompts, seed 42. 70% derive from `databricks/databricks-dolly-15k` instructions (CC-BY-SA 3.0),
  30% from synthetic task templates over a fixed topic list. 12 constraint families, one constraint on 69%
  and two on 31%, unsatisfiable combinations rejected at build time.
- Decontaminated against all 541 IFEval prompts and all 1,319 GSM8K test questions: normalised exact match
  plus word 5-gram Jaccard ≥ 0.6 → **0 removed**, max similarity 0.103. Constraint *families* overlap with
  IFEval by design; no test item is reused.
- 1,003 preference pairs: chosen = greedy answer that passes every constraint by a deterministic verifier;
  rejected = a real sampled model failure where one existed (25.1%), otherwise a minimal controlled violation
  of the same answer (74.9%). Chosen and rejected are length-matched (73.2 vs 73.7 words).

## Training

QLoRA, 4-bit NF4, LoRA r=16 α=32 on all linear layers, DPO β=0.1, lr 5e-5 cosine, 2 epochs, effective batch
16, max length 1024, paged AdamW 8-bit, 126 steps, 17.3 min, peak VRAM 2.39 GB on one RTX 4060 Laptop 8 GB.
Unsloth was attempted and could not be installed (wheel download failed at the transport layer); TRL 1.19 +
PEFT 0.22 were used instead — same 4-bit QLoRA + DPO objective, no Unsloth kernels.

## Limitations — read these before using it

1. **Exact counts are unreliable.** It frequently lands one word/sentence/bullet off. On 50 held-out prompts
   drawn from the training distribution it passes 18/50 constraints (base model: 19/50) — the IFEval gain is
   real but does not clearly transfer to that slice at n = 50.
2. **Answer formatting degraded on maths.** GSM8K strict-match fell 0.3563 → 0.2843 because the model stopped
   emitting `#### <number>` (share of unparseable answers 44.7% → 60.3%), even though exact-match under
   flexible extraction rose. Pair this model with a robust answer extractor, not a strict regex.
3. **GRPO did not help.** A verifier-reward GRPO run (4 generations, 512-token cap, 60 steps) produced no
   measurable gain and cost ~1 point of IFEval; 73% of sampled completions carried no advantage. It is
   documented here rather than hidden.
4. **Surface rewards can be gamed.** A few "passing" answers satisfy length or closing-phrase constraints
   while being vacuous or padded. The verifier checks form, not usefulness.
5. **English, chat-formatted, 1.5B.** No safety tuning was done; it will reproduce the base model's biases.
6. Trained on Dolly-15k-derived text; the derived prompt set is released only as a generator script
   (`scripts/build_prompts.py` + seed 42) to avoid redistributing the source corpus.

## How to run

vLLM (bf16):

```bash
vllm serve <this-repo>/dpo_merged --max-model-len 2048
```

vLLM (AWQ, ~2.6× smaller, 2× faster):

```bash
vllm serve <this-repo>/dpo_awq --max-model-len 2048
```

llama.cpp (CPU):

```bash
llama-completion -m dpo_q4_k_m.gguf -p "Answer in exactly 25 words: what is the water cycle?" -n 96 --temp 0
```

Measured on an RTX 4060 Laptop 8 GB: vLLM bf16 67 / 254 / 946 tok/s and AWQ 134 / 512 / 1819 tok/s at
concurrency 1 / 4 / 16 (128 output tokens), versus 37 tok/s for a plain HF `generate` loop.

## Reproduce

The training and evaluation code, raw eval logs, training curves and the full LOG are in the project
repository: https://github.com/deepak282886/qwen-constraint-dpo. Every number above is from a logged run with
the exact command recorded. Per-sample lm-eval dumps are **not** redistributed (they embed IFEval/GSM8K
prompt text); they are regenerated by the commands in that repository's README.
