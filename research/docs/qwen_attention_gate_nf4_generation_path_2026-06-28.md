# Qwen Attention Gate vs NF4 Generation Path

## Purpose

After DSQ and DAC failed to produce usable recovery evidence, this pass tested the stronger `attention_gate` path against a fresh boundary NF4 baseline on the same v4 held-out generation split.

This pass deliberately did not test DSQ, DAC, or MLP/down-projection compression.

## Fixed Setup

- Model: `Qwen/Qwen3-0.6B`
- Corpus: `benchmarks/qwen_eval_corpus_v4.jsonl`
- Eval split: `validation`
- Generation split: `test`
- Generation records: `28`
- Max new tokens: `32`
- Boundary policy: leave first 2 and last 2 decoder layers full precision
- Adapter target family: `attention_gate`
- Adapter rank/alpha: `8 / 16`
- Adapter LR: `5e-5`
- Steps: `112`
- Checkpoint selection: validation generation quality
- Early gate: stop if first/best checkpoint generation score stays below `0.05`

## Artifacts

- `artifacts/attention_gate_path_baseline_bf16_nf4_v4.json`
- `artifacts/attention_gate_path_lora_baseline_v4.json`
- `artifacts/attention_gate_path_dora_v4.json`
- `artifacts/attention_gate_path_hgf_v4.json`
- `artifacts/attention_gate_path_lambda_warmup28_v4.json`
- `artifacts/attention_gate_path_no_distill_v4.json`

## Commands

Baseline:

```powershell
python examples\qwen_baseline_compare.py --corpus-jsonl benchmarks\qwen_eval_corpus_v4.jsonl --eval-split validation --generation-split test --generation-records 28 --max-new-tokens 32 --exclude-start-layers 2 --exclude-end-layers 2 --include-bnb-4bit --json-out artifacts\attention_gate_path_baseline_bf16_nf4_v4.json
```

LoRA baseline:

```powershell
python examples\qwen_adapter_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v4.jsonl --adapter-rank 8 --adapter-alpha 16 --adapter-lr 5e-5 --steps 112 --eval-checkpoint-every 28 --exclude-start-layers 2 --exclude-end-layers 2 --target-family attention_gate --train-objective mixed-lm-qa-sft --mixed-qa-ratio 0.67 --distill-weight 0.1 --distill-temperature 2 --distill-teacher-mode cached-lambda0 --distill-token-mode context --checkpoint-selection generation --checkpoint-generation-split validation --checkpoint-generation-records 20 --generation-split test --generation-records 28 --max-new-tokens 32 --checkpoint-max-new-tokens 32 --min-generation-score-to-continue 0.05 --json-out artifacts\attention_gate_path_lora_baseline_v4.json
```

The other adapter rows used the same command plus one changed flag:

- DoRA: `--use-dora`
- HGF: `--use-hgf`
- Lambda warmup: `--lambda-warmup-steps 28`
- No distillation: `--distill-weight 0.0`

## Results

| Path | Loss | Test F1 | Test Recall | Exact | 2-gram Rep. | 3-gram Rep. | Semantic Sim. | Peak MB | Early Stop | Val Gen Score | Recovery |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| full-bfloat16 | 5.8155 | 0.2598 | 0.4566 | 0.0714 | 0.2288 | 0.1751 | 0.5257 | 1273.15 | n/a | n/a | n/a |
| boundary NF4 | 5.8490 | 0.2345 | 0.4328 | 0.0714 | 0.2111 | 0.1499 | 0.4867 | 1345.97 | n/a | n/a | n/a |
| `attention_gate` LoRA | 8.0602 | 0.0128 | 0.0126 | 0.0000 | 0.2765 | 0.2186 | 0.0751 | 1714.95 | yes | 0.0176 | 0.5981 |
| `attention_gate` DoRA | 8.1549 | 0.0181 | 0.0130 | 0.0000 | 0.1700 | 0.1457 | 0.0838 | 3004.59 | yes | 0.0184 | 0.5811 |
| `attention_gate` HGF | 11.3845 | 0.0205 | 0.0321 | 0.0000 | 0.5999 | 0.5058 | 0.0732 | 1763.25 | yes | 0.0094 | 0.0028 |
| `attention_gate` lambda warmup 28 | 7.2802 | 0.1072 | 0.1954 | 0.0000 | 0.6501 | 0.5526 | 0.1248 | 1801.60 | no | 0.2512 | 0.7377 |
| `attention_gate` no distill | 8.1075 | 0.0079 | 0.0061 | 0.0000 | 0.2344 | 0.2105 | 0.0798 | 1637.14 | yes | 0.0396 | 0.5896 |

## Interpretation

Boundary NF4 remains the quality baseline. On the fresh v4 run it scored `0.2345` held-out F1 and `0.4328` expected-token recall while staying far below the 6GB target.

Plain `attention_gate` LoRA is not viable under the current objective. It stopped at the first generation checkpoint and produced near-zero held-out F1.

DoRA did not help. It had slightly higher F1 than LoRA, but still stopped at the first checkpoint and used materially more peak VRAM.

HGF was worse. It nearly failed to recover loss at all and produced highly repetitive generations.

No-distillation was not enough. It got closer to the early gate than LoRA, with validation score `0.0396`, but still stopped at step 28 and produced the weakest final held-out F1.

Lambda warmup is the only useful signal in this matrix. It prevented early collapse, completed all 112 steps, improved validation generation score to `0.2512`, and raised final test F1 to `0.1072`. That is still less than half of the fresh boundary NF4 F1 and came with very high repetition (`0.6501` 2-gram repetition), so it is a recovery hook, not a competitive model result.

## Decision

Do not continue plain `attention_gate` LoRA, DoRA, HGF, or no-distill as standalone paths.

Keep lambda warmup as a useful training stabilizer. The next useful experiment should apply lambda warmup to the prior stronger `qkv` boundary path or combine it with a better generation objective. It should not be framed as an `attention_gate` win until held-out generation quality approaches NF4 and repetition drops substantially.

NF4 remains the quality and deployment baseline to beat.
