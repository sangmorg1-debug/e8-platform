# Qwen QA-SFT Objective Probe - 2026-06-27

## Goal

Change the training objective and data, not just checkpoint selection.

The previous generation-selected checkpoint gate proved that held-out
generation can choose a different checkpoint, but it did not make generation
usable. This pass adds an answer-supervised objective so the compressed Qwen
path trains directly on prompt completion rows.

## Implementation

Added:

```powershell
--train-objective qa-sft
```

The new objective builds batches from corpus rows with `prompt` and `expected`
fields:

```text
Question: {prompt}
Answer: {expected}
```

Labels mask the question/prompt prefix and padding with `-100`, so the task loss
is computed only on answer tokens. The old next-token language-model objective
remains available as:

```powershell
--train-objective lm
```

The corpus generator now assigns prompt rows to train, validation, and test
splits. Train prompts feed QA-SFT. Validation prompts score checkpoint
selection. Test prompts remain held out for final generation quality.

## Proof Commands

Cached-teacher distillation kept:

```powershell
python examples\qwen_hybrid_pack_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v1.jsonl --train-objective qa-sft --seq-len 64 --train-batches 16 --eval-batches 8 --steps 56 --checkpoint-selection generation --checkpoint-generation-split validation --checkpoint-generation-records 4 --checkpoint-max-new-tokens 32 --generation-records 4 --max-new-tokens 32 --json-out artifacts\qwen_attention_gate_qa_sft_generation_smoke56.json --pack-out artifacts\qwen_attention_gate_qa_sft_generation_smoke56_projection_only_packed.pt --max-loss-delta 0.10
```

Cached-teacher distillation disabled:

```powershell
python examples\qwen_hybrid_pack_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v1.jsonl --train-objective qa-sft --seq-len 64 --train-batches 16 --eval-batches 8 --steps 56 --distill-weight 0 --checkpoint-selection generation --checkpoint-generation-split validation --checkpoint-generation-records 4 --checkpoint-max-new-tokens 32 --generation-records 4 --max-new-tokens 32 --json-out artifacts\qwen_attention_gate_qa_sft_nodistill_generation_smoke56.json --pack-out artifacts\qwen_attention_gate_qa_sft_nodistill_generation_smoke56_projection_only_packed.pt --max-loss-delta 0.10
```

## Results

| Metric | QA-SFT + distill 2 | QA-SFT + distill 0 | Previous LM baseline |
| --- | ---: | ---: | ---: |
| Best checkpoint | step 56 | step 56 | step 84 |
| Best validation recovery | 50.74% | 45.30% | 77.49% |
| Validation generation score | 0.0425 | 0.0207 | 0.1711 |
| Source validation loss | 9.9506 | 10.4072 | 8.1058 |
| Reload validation loss | 9.9621 | 10.4136 | 8.1071 |
| Pack/reload loss delta | 0.0116 | 0.0064 | 0.0013 |
| Source exact-substring rate | 0.00 | 0.00 | 0.00 |
| Source avg token-overlap F1 | 0.0000 | 0.0501 | 0.0143 |
| Source expected-token recall | 0.0000 | 0.0653 | 0.0167 |
| Peak source VRAM | 1933.12 MB | 1933.12 MB | 4788.85 MB |

Both QA-SFT runs stayed well under the 6144 MB target and preserved
pack/reload equivalence. The result is still negative for generation quality.

## Interpretation

QA-SFT changes the objective and data path correctly, but this short run does
not improve held-out generation. With distillation weight 2, the model still
collapses into punctuation-like completions. With distillation disabled,
answer-token training loss drops faster and source token overlap increases
slightly, but validation loss recovery gets worse and generated answers are
still not useful.

This means the problem is not only checkpoint selection. It is also not solved
by a small answer-only SFT layer on eight train prompts. The next objective
work should add more QA train rows and a less conflicting objective, such as a
mixed LM plus answer-SFT schedule or a smaller teacher loss applied only where
it does not suppress answer learning. Longer runs should wait until the
validation generation score moves before increasing step count.
