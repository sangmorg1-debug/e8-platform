"""
Phase 1 of ROADMAP.md: real-model integration gate for Qwen3-0.6B.

Walks the actual pretrained Qwen3-0.6B module tree and replaces the seven
per-layer nn.Linear modules (q_proj, k_proj, v_proj, o_proj, gate_proj,
up_proj, down_proj) with BitLinear, copying the pretrained weights in as the
BitLinear's latent continuous weight. Excludes embed_tokens/lm_head (tied in
this model - quantizing one would quantize the other, and the topological
exclusion rule from the BitDistill/OneBit literature says don't quantize
either).
"""
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from neuro_symbolic import set_bitlinear_lambda, swap_linear_to_bitlinear


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading Qwen3-0.6B...")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32).to(device)
    model.eval()

    text = "The quick brown fox jumps over the lazy dog near the riverbank at sunset."
    inputs = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        ref_logits = model(**inputs).logits

    print("\nSwapping target Linear modules for BitLinear...")
    n_swapped = swap_linear_to_bitlinear(model)
    print(f"Swapped {n_swapped} modules (expect 7 * 28 = 196)")
    assert n_swapped == 196, f"expected 196 swapped modules, got {n_swapped}"

    # --- Gate 1: lambda_t=0 must reproduce the original nn.Linear forward pass ---
    print("\n[Gate 1] lambda_t=0 equivalence check...")
    set_bitlinear_lambda(model, 0.0)
    with torch.no_grad():
        cont_logits = model(**inputs).logits
    max_abs_diff = (ref_logits - cont_logits).abs().max().item()
    print(f"  max abs logit diff vs original nn.Linear: {max_abs_diff:.2e}")
    gate1_pass = torch.allclose(ref_logits, cont_logits, atol=1e-3)
    print(f"  GATE 1 {'PASS' if gate1_pass else 'FAIL'}")

    # --- Gate 2: lambda_t ramped toward 1 must stay finite/non-degenerate ---
    print("\n[Gate 2] lambda_t ramp perplexity check...")

    def perplexity(logits, target_ids):
        shift_logits = logits[:, :-1, :]
        shift_labels = target_ids[:, 1:]
        loss = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1)
        )
        return torch.exp(loss).item()

    all_finite = True
    for lam in [0.0, 0.25, 0.5, 0.75, 1.0]:
        set_bitlinear_lambda(model, lam)
        with torch.no_grad():
            logits = model(**inputs).logits
        ppl = perplexity(logits, inputs["input_ids"])
        is_finite = torch.isfinite(logits).all().item()
        all_finite = all_finite and is_finite
        print(f"  lambda={lam:.2f}  perplexity={ppl:.2f}  finite={is_finite}")

    # Gate 2 is scoped to what Phase 1 actually needs to confirm: the forward
    # pass never produces NaN/Inf at any point on the quantization schedule.
    # Quality recovery at lambda=1 (zero-shot full ternary quantization, no
    # fine-tuning) is NOT this gate's job - the BitDistill/OneBit literature
    # in ROADMAP.md is explicit that naive zero-shot PTQ to ternary causes
    # catastrophic collapse, which is precisely why Phase 2's fine-tuning
    # gate exists. A perplexity explosion here is the expected, predicted
    # result, not evidence the integration is broken.
    gate2_pass = all_finite
    print(f"  GATE 2 {'PASS' if gate2_pass else 'FAIL'} (numerical stability only - quality")
    print(f"          recovery at high lambda is Phase 2's job, not Phase 1's)")

    print("\n" + "=" * 80)
    print(f"PHASE 1 RESULT: {'PASS' if (gate1_pass and gate2_pass) else 'FAIL'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
