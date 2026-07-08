# QKV Adapter-on-Packed Result - 2026-06-28

## Question

After `qkv + lambda_warmup28` failed to improve held-out generation, the next
question was whether the adapter should train on the same packed base used for
inference instead of training on `BitLinear` and packing afterward.

This run tests plain LoRA adapters on top of packed 2-bit ternary-coded `qkv`
projections. DoRA and HGF were intentionally excluded because the packed base
does not expose continuous base weights for weight-decomposition adapters.

## Implementation

The new path adds:

- `pack_bitlinear_modules(...)` in `neuro_symbolic.qwen_surgery`, which replaces
  selected `BitLinear` modules with `FusedPacked2BitLinear` or
  `FusedPackedTernaryLinear` initialized from the lambda-1 quantized weights.
- `--adapter-on-packed` and `--packed-bits {1,2}` in
  `examples/qwen_adapter_smoke.py`.
- A BF16 packed-backward fix in `neuro_symbolic.kernels` and
  `neuro_symbolic.triton_kernels`, casting reconstructed packed weights to the
  activation or gradient dtype at matmul time.
- A cached lambda-0 teacher override so `--adapter-on-packed` still distills
  from the pre-packed lambda-0 teacher rather than accidentally using the
  packed lambda-1 path as teacher.

## Mechanical Smoke

Command:

```powershell
python examples\qwen_adapter_smoke.py `
  --corpus-jsonl benchmarks\qwen_eval_corpus_v4.jsonl `
  --adapter-on-packed `
  --packed-bits 2 `
  --adapter-rank 8 `
  --adapter-alpha 16 `
  --adapter-lr 5e-5 `
  --steps 4 `
  --eval-checkpoint-every 4 `
  --train-batches 4 `
  --eval-batches 2 `
  --exclude-start-layers 2 `
  --exclude-end-layers 2 `
  --target-family qkv `
  --train-objective mixed-lm-qa-sft `
  --mixed-qa-ratio 0.67 `
  --distill-weight 0.1 `
  --distill-temperature 2 `
  --distill-teacher-mode cached-lambda0 `
  --distill-token-mode context `
  --checkpoint-selection generation `
  --checkpoint-generation-split validation `
  --checkpoint-generation-records 2 `
  --generation-split test `
  --generation-records 2 `
  --max-new-tokens 16 `
  --checkpoint-max-new-tokens 16 `
  --adapter-save-out artifacts\adapter_on_packed_qkv_smoke_adapter.pt `
  --json-out artifacts\adapter_on_packed_qkv_smoke_v4.json
```

Result:

- completed 4 BF16 CUDA training steps on packed `qkv`
- packed modules: `72`
- trainable adapter parameters: `1,376,256`
- adapter save/reload loss delta: `0.000000`
- peak allocated VRAM: `2421.76 MB`

## Full Evidence Run

Command:

```powershell
python examples\qwen_adapter_smoke.py `
  --corpus-jsonl benchmarks\qwen_eval_corpus_v4.jsonl `
  --adapter-on-packed `
  --packed-bits 2 `
  --adapter-rank 8 `
  --adapter-alpha 16 `
  --adapter-lr 5e-5 `
  --steps 112 `
  --eval-checkpoint-every 28 `
  --exclude-start-layers 2 `
  --exclude-end-layers 2 `
  --target-family qkv `
  --train-objective mixed-lm-qa-sft `
  --mixed-qa-ratio 0.67 `
  --distill-weight 0.1 `
  --distill-temperature 2 `
  --distill-teacher-mode cached-lambda0 `
  --distill-token-mode context `
  --checkpoint-selection generation `
  --checkpoint-generation-split validation `
  --checkpoint-generation-records 20 `
  --generation-split test `
  --generation-records 28 `
  --max-new-tokens 32 `
  --checkpoint-max-new-tokens 32 `
  --min-generation-score-to-continue 0.05 `
  --adapter-save-out artifacts\adapter_on_packed_qkv_v4_adapter.pt `
  --json-out artifacts\adapter_on_packed_qkv_v4.json
```

Result:

- completed all 112 steps
- selected checkpoint: step `56`
- validation generation selection score: `0.336855079090259`
- adapter save/reload loss delta: `0.000000`
- peak allocated VRAM: `2421.78 MB`

## Comparison

| Run | Loss | Test F1 | Test Recall | Exact | Rep-2 | Rep-3 | Semantic | Peak VRAM | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Prior `qkv` best | 6.4486 | 0.1680 | 0.2712 | 0.0000 | n/a | n/a | n/a | 2492.63 MB | adapter on BitLinear |
| `qkv + lambda_warmup28` | 6.2933 | 0.1452 | 0.2355 | 0.0000 | 0.3791 | 0.2901 | 0.2728 | 1775.61 MB | better loss, worse generation |
| `qkv adapter-on-packed` | 6.4576 | 0.1680 | 0.2796 | 0.0000 | 0.3909 | 0.3114 | 0.2729 | 2421.78 MB | trains directly on packed base |
| NF4 baseline | 5.8490 | 0.2345 | 0.4328 | 0.0714 | 0.2111 | 0.1499 | 0.4867 | 1345.97 MB | still much stronger |

## Decision

Adapter-on-packed is mechanically viable and aligns the training path with the
packed inference path. It also slightly improves recall over the prior `qkv`
best (`0.2796` vs `0.2712`) while exactly preserving adapter save/reload loss.

It is not a quality breakthrough. Test F1 is effectively tied with the prior
`qkv` best (`0.16799` vs `0.16804`) and remains far below NF4 (`0.2345`).
Repetition is still high and exact-match remains zero.

The next useful work is not another broad schedule sweep. The next two narrow
tests should be:

1. Run the same adapter-on-packed path with `--packed-bits 1` to measure whether
   base-3 ternary packing changes quality, speed, or VRAM.
2. Add a repetition-aware checkpoint score or decoding constraint, because the
   current held-out generation failures are dominated by loops even when loss
   and recall recover.
