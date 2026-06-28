# Qwen Eval Corpus v4

## Purpose

`benchmarks/qwen_eval_corpus_v4.jsonl` expands the held-out generation gate
from the v3 corpus. The v3 final test split had only 12 prompt-answer records,
all from the Project N engineering prompt set. v4 adds a natural-QA test
holdout so future generation-quality decisions are less dependent on a tiny,
self-similar prompt set.

This is still an engineering gate, not a public benchmark.

## Builder Change

`examples/qwen_eval_corpus.py` now supports:

```powershell
--natural-qa-test-count N
```

Natural QA records are assigned in order:

1. First `--natural-qa-val-count` rows go to `validation`.
2. Next `--natural-qa-test-count` rows go to `test`.
3. Remaining rows go to `train` and may be augmented.

Validation and test natural-QA rows are never augmented.

Current default corpus paths now point to v4:

- `examples/qwen_eval_corpus.py`
- `examples/qwen_adapter_smoke.py`
- `examples/qwen_baseline_compare.py`

## Generation Command

```powershell
python examples\qwen_eval_corpus.py --out benchmarks\qwen_eval_corpus_v4.jsonl --include-natural-qa --natural-qa-augmentations 4 --natural-qa-val-count 8 --natural-qa-test-count 16 --train-prompt-augmentations 8 --min-records 120
```

Result:

| Split | Total Rows | Prompt Rows |
|---|---:|---:|
| train | 510 | 363 |
| validation | 60 | 20 |
| test | 48 | 28 |
| total | 618 | 411 |

Compared with v3:

| Corpus | Test Prompt Rows | Validation Prompt Rows |
|---|---:|---:|
| v3 | 12 | 20 |
| v4 | 28 | 20 |

The total row count is lower than v3 because 16 natural-QA records moved from
augmented training rows into unaugmented test rows. That is intentional.

## Baseline Reference

Command:

```powershell
python examples\qwen_baseline_compare.py --corpus-jsonl benchmarks\qwen_eval_corpus_v4.jsonl --eval-split validation --generation-split test --generation-records 28 --max-new-tokens 32 --exclude-start-layers 2 --exclude-end-layers 2 --include-bitsandbytes-8bit --include-bnb-4bit --json-out artifacts\qwen_baseline_compare_boundary2_v4.json
```

Result:

| Model Path | Loss | Test F1 | Test Recall | Exact | Peak MB |
|---|---:|---:|---:|---:|---:|
| Full bfloat16 | 5.8155 | 0.2598 | 0.4566 | 0.0714 | 1273.15 |
| bitsandbytes 8-bit | 5.8205 | 0.2442 | 0.4417 | 0.0714 | 1847.28 |
| boundary NF4 4-bit | 5.8490 | 0.2253 | 0.4261 | 0.0714 | 1258.42 |

## Interpretation

v4 is broader than v3 and includes easier general-knowledge prompts, so its raw
F1 numbers are not directly comparable to v3. Use v4 for future model
comparisons because it gives the final generation gate 28 prompt rows instead
of 12.

The baseline-to-beat remains boundary NF4 on the same v4 command.
