# Qwen Mixed Objective Generation Probe - 2026-06-27

## Goal

Try the next objective/data changes against the held-out generation gate:

1. add more train QA rows,
2. mix document language-model batches with answer-supervised QA batches,
3. reduce/selectively apply cached-teacher distillation so answer tokens are not
   always pulled toward the teacher distribution.

The goal remains held-out generation quality, not just validation loss.

## Implementation

At the time of this probe, the corpus had 60 curated prompt-answer records and
this split:

| Split | Total records | Prompt rows |
| --- | ---: | ---: |
| train | 184 | 37 |
| validation | 52 | 12 |
| test | 32 | 12 |

Added:

```powershell
--train-objective mixed-lm-qa-sft
--mixed-qa-ratio 0.67
--distill-token-mode all|context|supervised
```

`mixed-lm-qa-sft` interleaves answer-only QA-SFT rows with document LM rows.
QA rows mask question/prompt labels and padding with `-100`. LM rows train all
tokens. `--distill-token-mode context` applies teacher KL to QA prompt tokens
and LM tokens while excluding QA answer tokens from teacher matching.

## Proof Commands

More QA rows, answer-only objective, original all-token distillation:

```powershell
python examples\qwen_hybrid_pack_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v1.jsonl --train-objective qa-sft --seq-len 64 --train-batches 24 --eval-batches 8 --steps 56 --checkpoint-selection generation --checkpoint-generation-split validation --checkpoint-generation-records 4 --checkpoint-max-new-tokens 32 --generation-records 4 --max-new-tokens 32 --json-out artifacts\qwen_attention_gate_qa_sft_moreqa_distill2_generation_smoke56.json --pack-out artifacts\qwen_attention_gate_qa_sft_moreqa_distill2_generation_smoke56_projection_only_packed.pt --max-loss-delta 0.10
```

Mixed LM+QA, original all-token distillation:

```powershell
python examples\qwen_hybrid_pack_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v1.jsonl --train-objective mixed-lm-qa-sft --mixed-qa-ratio 0.67 --seq-len 64 --train-batches 24 --eval-batches 8 --steps 56 --distill-weight 2 --distill-token-mode all --checkpoint-selection generation --checkpoint-generation-split validation --checkpoint-generation-records 4 --checkpoint-max-new-tokens 32 --generation-records 4 --max-new-tokens 32 --json-out artifacts\qwen_attention_gate_mixed_lm_qa_distill2_all_generation_smoke56.json --pack-out artifacts\qwen_attention_gate_mixed_lm_qa_distill2_all_generation_smoke56_projection_only_packed.pt --max-loss-delta 0.10
```

Mixed LM+QA, reduced context-only distillation:

```powershell
python examples\qwen_hybrid_pack_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v1.jsonl --train-objective mixed-lm-qa-sft --mixed-qa-ratio 0.67 --seq-len 64 --train-batches 24 --eval-batches 8 --steps 56 --distill-weight 0.5 --distill-token-mode context --checkpoint-selection generation --checkpoint-generation-split validation --checkpoint-generation-records 4 --checkpoint-max-new-tokens 32 --generation-records 4 --max-new-tokens 32 --json-out artifacts\qwen_attention_gate_mixed_lm_qa_distill05_context_generation_smoke56.json --pack-out artifacts\qwen_attention_gate_mixed_lm_qa_distill05_context_generation_smoke56_projection_only_packed.pt --max-loss-delta 0.10
```

## Results

| Metric | Prior LM baseline | QA-SFT, 8 train prompts | QA-SFT, 37 train prompts | Mixed, distill 2 all | Mixed, distill 0.5 context |
| --- | ---: | ---: | ---: | ---: | ---: |
| Best checkpoint | step 84 | step 56 | step 28 | step 28 | step 56 |
| Best validation recovery | 77.49% | 50.74% | 57.14% | 64.24% | 67.25% |
| Validation generation score | 0.1711 | 0.0425 | 0.1235 | 0.1627 | 0.0667 |
| Source validation loss | 8.1058 | 9.9506 | 9.4128 | 8.8168 | 8.5643 |
| Pack/reload loss delta | 0.0013 | 0.0116 | 0.0056 | 0.0010 | 0.0049 |
| Source held-out exact rate | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Source held-out token F1 | 0.0143 | 0.0000 | 0.0398 | 0.0365 | 0.0000 |
| Source held-out recall | 0.0167 | 0.0000 | 0.0541 | 0.0409 | 0.0000 |
| Peak source VRAM | 4788.85 MB | 1933.12 MB | 1933.13 MB | 1933.13 MB | 1933.13 MB |

All new runs stayed under 6144 MB and preserved pack/reload equivalence. The
best short-run validation loss recovery among the new objective probes was the
mixed objective with reduced context-only distillation at 67.25%. The best
validation generation score among the new objective probes was mixed LM+QA with
distill weight 2 on all tokens at 0.1627.

## Interpretation

The objective changes helped the engineering signal but did not solve model
quality.

More train QA rows improved answer-only QA-SFT over the previous 8-train-prompt
probe, but completions still collapsed. Mixing document LM batches with QA rows
improved validation recovery and validation generation score relative to
answer-only QA-SFT. Reducing distillation and applying it only to context tokens
improved validation loss recovery again, but the held-out generation outputs
collapsed to dots and had zero token overlap on the sampled test prompts.

That means the project is mechanically strong but not yet a proven real-world
useful compressed model:

- Proven: Qwen layer surgery, hybrid BitLinear recovery, block-cycling VRAM
  control, packed reload equivalence, E8 embedding damage isolation, and
  objective/generation-gated experiment plumbing under the 6GB target.
- Not proven: usable held-out prompt-answer generation after compression.
- Closest honest claim today: efficient real-model compression research
  prototype, not an efficient real-world assistant model.

The next quality step should not be another blind short sweep. It should either
increase real supervised data substantially, compare against a standard
quantization baseline, or change the compressed target/adapter strategy so the
model can generate non-collapsed answers before longer training is trusted.

That follow-up was started in
`docs/qwen_adapter_baseline_comparison_2026-06-27.md`, which records the later
train-only prompt augmentation, low-rank adapter probe, and bf16/bitsandbytes
baseline comparison.
