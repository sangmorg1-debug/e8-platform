# Qwen Small-First Release Gate and Residual Init Design

## Context

Project N can now convert Qwen3-0.6B projections to BitLinear, pack qkv
projections, train LoRA adapters on the packed base, prove adapter save/reload
equivalence, and stay under the 6GB VRAM target. The strongest compressed path
still does not match the boundary NF4 baseline on held-out generation quality:
token F1 and recall are lower, exact-answer rate is zero, and repetition remains
high.

The recent research pass points to two immediate lessons:

1. The project needs a stricter quality gate before longer training runs,
   because F1 alone can hide repetitive or semantically weak completions.
2. The adapter path should stop starting from a zero delta on top of an already
   damaged low-bit base. LoftQ/QuAILoRA-style residual initialization is the
   smallest research-backed change that fits the current adapter-on-packed
   architecture.

This design deliberately starts small. It should produce a low-cost signal
before committing GPU time to long training jobs or invasive QAT changes such as
Tequila deadzone reactivation, LoTA-QAF, or relational attention distillation.

## Goal

Build a small-first evaluation and recovery path that answers three questions:

1. Does a candidate beat or closely match NF4 under a release-style generation
   gate, not only token-overlap F1?
2. Does fair decoding reduce the repetition gap enough to change conclusions?
3. Does residual-SVD adapter initialization improve adapter-on-packed qkv
   recovery before training, or after a tiny training smoke?

## Non-Goals

- Do not run a long training job as part of this pass.
- Do not add heavy mandatory dependencies such as BERTScore, NLI models, or an
  LLM judge.
- Do not implement Tequila deadzone reactivation in this pass.
- Do not implement LoTA-QAF ternary adapters or t-SignSGD in this pass.
- Do not revisit MLP/down-projection compression unless the release gate shows
  the qkv path has become competitive.
- Do not alter or stage the existing unrelated dirty test file
  `tests/test_qwen_vram_smoke.py`.

## Approach

Use the existing Project N surfaces instead of building a parallel evaluator:

- Extend generation scoring in `examples/qwen_vram_smoke.py` with cheap,
  deterministic repetition metrics: distinct-1/2/3 and gzip compression ratio.
- Add decoding-profile support around `generate_completion_text(...)`, then
  thread it through adapter and baseline scripts.
- Add a new post-hoc release gate script that reads existing JSON artifacts and
  compares candidate vs NF4 with pass/fail thresholds.
- Add residual-SVD initialization to `LowRankAdapter` through
  `neuro_symbolic.qwen_surgery`, then expose it from `examples/qwen_adapter_smoke.py`.

The first implementation should stay dependency-light and unit-testable. If
optional semantic or LLM-judge metrics are needed later, they can be plugged into
the release gate after the deterministic gate is stable.

## Components

### 1. Deterministic Generation Metrics

Add to `score_generation_text(...)`:

- `distinct_1`, `distinct_2`, `distinct_3`
- `gzip_ratio`
- `generated_token_count` should continue to be reported through the current
  `generated_tokens` key.

Add aggregate fields to `evaluate_generation_quality(...)`:

- `avg_distinct_1`
- `avg_distinct_2`
- `avg_distinct_3`
- `avg_gzip_ratio`
- `max_gzip_ratio`

Define `gzip_ratio` as `raw_utf8_bytes / gzip_compressed_bytes`, using a
minimum denominator of 1. Under this definition, highly repetitive generations
produce larger ratios because they compress unusually well.

The release gate uses these metrics as guardrails against repeated boilerplate.
Existing F1, recall, exact-substring, repetition-2/3, and semantic-similarity
fields remain unchanged for compatibility with existing artifacts.

### 2. Decoding Profiles

Add a small profile layer over `generate_completion_text(...)`:

| Profile | Purpose | Generation options |
|---|---|---|
| `greedy` | current baseline | `do_sample=False` |
| `no_repeat` | deterministic repetition mitigation | `do_sample=False`, `no_repeat_ngram_size=3`, `repetition_penalty=1.15` |
| `sample_guarded` | low-temperature fallback for entropy collapse checks | `do_sample=True`, `temperature=0.6`, `top_p=0.95`, `repetition_penalty=1.15` |

Every script that reports held-out generation should record the selected
decoding profile in JSON. The default remains `greedy` to avoid changing old
run semantics.

### 3. Release Gate Script

Add `examples/qwen_release_gate.py`.

Inputs:

- `--baseline-json PATH`: expected to be the NF4/BF16 baseline comparison JSON.
- `--candidate-json PATH`: expected to be an adapter or packed candidate JSON.
- `--baseline-name NAME`
- `--candidate-name NAME`
- `--json-out PATH` optional.

The script extracts generation quality from either `generation_quality` or
`source_generation_quality`. If old artifacts include raw per-record
`generated` text but do not include distinct/gzip fields, the script recomputes
those fields post-hoc instead of requiring a fresh GPU run. It then emits:

- metric table
- candidate-minus-baseline deltas
- pass/fail gate result
- any missing-metric warnings

Initial pass criteria:

- candidate peak allocated VRAM must be below 6144 MB when peak is present
- candidate F1 must be at least 90% of NF4 F1
- candidate recall must be at least 80% of NF4 recall
- candidate exact-answer rate must be nonzero
- candidate repetition-2 must be no worse than `NF4 rep2 + 0.10`
- candidate repetition-3 must be no worse than `NF4 rep3 + 0.10`
- candidate semantic similarity must be at least 80% of NF4 when available
- candidate max gzip ratio must be at most `4.5`

The thresholds are deliberately strict enough to prevent a "release quality"
claim from a repetitive model, but loose enough to identify a near-miss worth
training longer.

### 4. Residual-SVD Adapter Initialization

Add `adapter_init` support to `LowRankAdapter`:

- `zero`: current LoRA behavior
- `residual_svd`: initialize LoRA so the adapter delta approximates
  `W_full_precision - W_quantized`

For a base module with full-precision reference weight `W` and quantized
effective weight `Q`, compute a rank-r SVD of `R = W - Q`, then initialize:

- `lora_b.weight = U_r * sqrt(S_r)`
- `lora_a.weight = sqrt(S_r) * Vh_r / scaling`

The adapter output is still multiplied by the existing LoRA `scaling`, so the
initial effective delta approximates `R`.

For adapter-on-packed, residual initialization must occur before replacing the
BitLinear module with a packed layer or must receive an explicit captured
reference/quantized residual. The implementation plan should pick the smaller
safe route after inspecting the current packed flow.

### 5. Small-First Run Policy

Run order:

1. Unit tests only: scoring, gate extraction, release thresholds, decoding profile
   argument plumbing, residual-SVD math on toy linear layers.
2. Post-hoc gate on existing NF4 and adapter-on-packed artifacts.
3. Tiny GPU smoke:
   - `qkv`
   - adapter-on-packed
   - rank 8
   - residual-SVD init
   - 4 training steps
   - 2 validation generation records
   - 2 test generation records
   - greedy and no-repeat profiles if runtime is acceptable
4. Only if the tiny smoke beats zero-init on release-gate deltas, run the
   existing 112-step qkv adapter-on-packed comparison.

## Error Handling

- Missing artifact fields should produce explicit warnings and a failed gate
  unless the field is documented as optional.
- Decoding profiles should reject unknown names with a clear `ValueError`.
- Residual-SVD initialization should reject wrapped modules that cannot expose a
  compatible full-precision reference and quantized effective weight.
- If SVD fails on GPU due to dtype/device support, the implementation may move
  the residual matrix to CPU in float32 for initialization, then copy LoRA
  weights back to the adapter device and dtype.

## Testing

Add focused tests without touching the currently dirty
`tests/test_qwen_vram_smoke.py`:

- `tests/test_generation_release_gate.py`
  - distinct-n and gzip metrics identify repeated text
  - gate fails a repetitive candidate even with decent F1
  - gate passes a near-NF4 candidate with acceptable repetition
  - extractor handles both `generation_quality` and `source_generation_quality`
- `tests/test_decoding_profiles.py`
  - profile names map to expected generation kwargs
  - default profile preserves current greedy behavior
- `tests/test_residual_svd_adapter_init.py`
  - residual-SVD init reduces Frobenius error versus zero init on a toy matrix
  - adapter scaling is accounted for correctly
  - incompatible modules fail clearly

Full verification before any quality claim:

```powershell
python -m pytest tests -q
```

GPU verification is separate from unit-test completion and should record exact
commands, artifact paths, peak VRAM, and release-gate output.

## Decision Rule

After the tiny smoke:

- If residual-SVD improves release-gate deltas versus zero-init without hurting
  VRAM, promote it to the next 112-step qkv adapter-on-packed run.
- If decoding profile changes reduce repetition but F1/recall still trail NF4,
  keep the decoding profile as a fair-eval option but do not call the model
  release-quality.
- If residual-SVD does not help, the next research-backed implementation should
  be Extra RMSNorm plus gradual quantization as a controlled ablation, not
  another blind LR/rank sweep.

## References

- Extra RMSNorm for 1.58-bit fine-tuning: https://arxiv.org/abs/2505.08823
- BitNet Distillation: https://arxiv.org/abs/2510.13998
- Unified Progressive Quantization: https://openreview.net/forum?id=7133LhmfQx
- Tequila deadzone reactivation: https://arxiv.org/abs/2509.23809
- QuAILoRA: https://arxiv.org/abs/2410.14713
- LoftQ: https://arxiv.org/abs/2310.08659
- LoTA-QAF: https://arxiv.org/abs/2505.18724
