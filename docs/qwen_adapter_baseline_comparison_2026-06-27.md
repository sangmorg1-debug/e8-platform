# Qwen Adapter and Baseline Comparison - 2026-06-27

## Goal

Try the three next quality tracks before claiming the compressed Qwen path is
useful:

1. add substantially more supervised train prompt rows,
2. try a better adaptation strategy with local low-rank adapters on the
   compressed target,
3. compare against a standard uncompressed baseline on the same held-out
   generation prompts.

The optimization target is held-out generation quality, not validation loss
alone.

## Corpus Update

Regenerated with train-only prompt augmentation:

```powershell
python examples\qwen_eval_corpus.py --out benchmarks\qwen_eval_corpus_v1.jsonl --min-records 120 --train-prompt-augmentations 8
```

Checked-in corpus:

| Split | Records | Prompt rows |
| --- | ---: | ---: |
| train | 480 | 333 |
| validation | 52 | 12 |
| test | 32 | 12 |

All `qa-aug-*` rows are train-only. Validation and test remain held out.

## Track 1: More Supervised Data on the Existing Compressed Path

```powershell
python examples\qwen_hybrid_pack_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v1.jsonl --train-objective mixed-lm-qa-sft --mixed-qa-ratio 0.67 --seq-len 64 --train-batches 64 --eval-batches 8 --steps 56 --distill-weight 2 --distill-token-mode all --checkpoint-selection generation --checkpoint-generation-split validation --checkpoint-generation-records 4 --checkpoint-max-new-tokens 32 --generation-records 4 --max-new-tokens 32 --json-out artifacts\qwen_attention_gate_mixed_lm_qa_aug64_distill2_all_generation_smoke56.json --pack-out artifacts\qwen_attention_gate_mixed_lm_qa_aug64_distill2_all_generation_smoke56_projection_only_packed.pt --max-loss-delta 0.10
```

| Metric | Value |
| --- | ---: |
| Best checkpoint | step 28 |
| Best validation recovery | 67.50% |
| Best validation generation score | 0.0000 |
| Source validation loss | 8.5435 |
| Pack/reload loss delta | 0.0007 |
| Held-out exact rate | 0.00 |
| Held-out token F1 | 0.0000 |
| Held-out expected-token recall | 0.0000 |
| Peak source VRAM | 1933.17 MB |
| Reload peak VRAM | 2426.60 MB |

This preserved pack/reload equivalence and stayed far under the 6144 MB target,
but generation collapsed to repeated punctuation. More supervised rows alone did
not make the compressed model useful.

## Track 2: Local Low-Rank Adapters on the Compressed Target

Implementation added:

- `LowRankAdapter`
- `add_low_rank_adapters()`
- `collect_low_rank_adapter_parameters()`
- `freeze_non_adapter_parameters()`

The adapter starts as an exact zero-delta wrapper because the output projection
is zero-initialized.

```powershell
python examples\qwen_adapter_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v1.jsonl --train-objective mixed-lm-qa-sft --mixed-qa-ratio 0.67 --seq-len 64 --train-batches 64 --eval-batches 8 --steps 56 --adapter-rank 4 --adapter-alpha 8 --adapter-lr 0.0005 --distill-weight 0.5 --distill-token-mode context --checkpoint-selection generation --checkpoint-generation-split validation --checkpoint-generation-records 4 --checkpoint-max-new-tokens 32 --generation-records 4 --max-new-tokens 32 --json-out artifacts\qwen_attention_gate_lora_r4_mixed_aug64_distill05_context_generation_smoke56.json
```

| Metric | Value |
| --- | ---: |
| Added adapters | 140 |
| Trainable adapter tensors | 280 |
| Trainable adapter parameters | 1,605,632 |
| Best generation-selected checkpoint | step 28 |
| Step 28 validation recovery | 71.49% |
| Step 28 validation generation score | 0.0989 |
| Step 56 validation recovery | 75.66% |
| Step 56 validation generation score | 0.0000 |
| Source held-out exact rate | 0.00 |
| Source held-out token F1 | 0.0455 |
| Source held-out expected-token recall | 0.0263 |
| Peak source VRAM | 1725.37 MB |

This is the first current path that crosses 70% validation recovery under 6GB.
It is also cheaper than the block-cycling full compressed training proof because
only about 1.6M adapter parameters are trainable. However, the held-out
generation output is still mostly punctuation/filler, so it is not a useful
assistant-quality model yet.

## Track 3: Direct Baseline Comparison

```powershell
python examples\qwen_baseline_compare.py --corpus-jsonl benchmarks\qwen_eval_corpus_v1.jsonl --eval-batches 8 --generation-records 4 --max-new-tokens 32 --include-bitsandbytes-8bit --json-out artifacts\qwen_baseline_compare_bfloat16_bnb8_generation.json
```

| Metric | Full bf16 baseline |
| --- | ---: |
| Validation loss | 5.8155 |
| Held-out exact rate | 0.00 |
| Held-out token F1 | 0.1805 |
| Held-out expected-token recall | 0.2303 |
| Generation selection score | 0.4108 |
| Peak allocated VRAM | 1273.15 MB |

The full bf16 baseline does not answer the project-specific prompts perfectly,
but it generates coherent natural language and clearly beats the compressed
paths on lexical held-out quality.

The optional bitsandbytes 8-bit baseline did not run in this environment:

```text
AttributeError: 'Qwen3ForCausalLM' object has no attribute 'set_submodule'
```

That is recorded as a local baseline gap, not evidence that 8-bit quantization is
bad.

## Interpretation

Project N has proven the mechanical efficiency pieces on a real Qwen model:
layer surgery, selective compression, low VRAM training, pack/reload equivalence,
E8 embedding damage isolation, and adapter-only recovery all work under the 6GB
budget.

It has not yet proven a real-world useful compressed assistant. The best honest
current claim is:

> Low-rank adapters on the compressed `attention_gate` target can recover more
> than 70% of the validation loss regression under 6GB, but held-out generation
> quality remains far below the uncompressed baseline.

The next proof should prioritize generation quality directly:

1. package/save/reload adapter state so the promising adapter path is
   reproducible,
2. try higher-rank or targeted adapters while keeping the same held-out
   generation gate,
3. collect more natural answer data instead of template augmentation,
4. repair or replace the 8-bit baseline so competitiveness is measured against
   a real standard quantization path.
