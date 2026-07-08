from pathlib import Path

import json
import torch
import torch.nn as nn
import math
from types import SimpleNamespace

from neuro_symbolic import BitLinear, QWEN3_BITLINEAR_TARGETS


class TinyAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x):
        return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))


class TinyMLP(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.down_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyLayer(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.self_attn = TinyAttention(hidden_size)
        self.mlp = TinyMLP(hidden_size)
        self.keep_full_precision = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x):
        return self.keep_full_precision(x + self.self_attn(x) + self.mlp(x))


class TinyBackbone(nn.Module):
    def __init__(self, hidden_size, layers):
        super().__init__()
        self.layers = nn.ModuleList([TinyLayer(hidden_size) for _ in range(layers)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class TinyQwen(nn.Module):
    def __init__(self, hidden_size=8, layers=2):
        super().__init__()
        self.model = TinyBackbone(hidden_size, layers)

    def forward(self, x):
        return self.model(x)


def test_qwen_integration_delegates_surgery_to_core_api():
    source = (Path(__file__).parent.parent / "examples/qwen_integration.py").read_text()

    assert "def swap_to_bitlinear" not in source
    assert "def set_all_lambda" not in source
    assert "TARGET_LINEAR_NAMES =" not in source
    assert "swap_linear_to_bitlinear" in source
    assert "set_bitlinear_lambda" in source


def test_prepare_qwen_for_block_cycling_freezes_everything_except_bitlinear():
    from examples.qwen_vram_smoke import prepare_qwen_for_block_cycling

    model = TinyQwen(layers=3)

    setup = prepare_qwen_for_block_cycling(
        model,
        use_checkpoint=False,
        lambda_value=0.25,
        lr=1e-3,
        inactive_lr=1e-5,
    )

    assert setup.swapped_modules == 3 * len(QWEN3_BITLINEAR_TARGETS)
    assert len(setup.blocks) == 3
    assert setup.optimizer.active_block_idx == 0
    assert setup.trainable_parameter_tensors == 3 * len(QWEN3_BITLINEAR_TARGETS)

    trainable_ids = {id(param) for param in model.parameters() if param.requires_grad}
    bitlinear_ids = {id(module.weight) for module in model.modules() if isinstance(module, BitLinear)}

    assert trainable_ids == bitlinear_ids
    assert all(module.lambda_t.item() == 0.25 for module in model.modules() if isinstance(module, BitLinear))
    assert not model.model.layers[0].keep_full_precision.weight.requires_grad


def test_prepare_qwen_for_block_cycling_accepts_target_family_and_scaling_mode():
    from examples.qwen_vram_smoke import prepare_qwen_for_block_cycling, target_modules_for_family

    model = TinyQwen(layers=2)
    mlp_targets = target_modules_for_family("mlp")

    setup = prepare_qwen_for_block_cycling(
        model,
        use_checkpoint=False,
        lambda_value=1.0,
        lr=1e-3,
        inactive_lr=0.0,
        target_modules=mlp_targets,
        scaling_mode="row-mean",
    )

    assert mlp_targets == ("down_proj", "gate_proj", "up_proj")
    assert setup.swapped_modules == 2 * 3
    assert len(setup.blocks) == 2
    assert isinstance(model.model.layers[0].mlp.gate_proj, BitLinear)
    assert isinstance(model.model.layers[0].mlp.up_proj, BitLinear)
    assert isinstance(model.model.layers[0].mlp.down_proj, BitLinear)
    assert not isinstance(model.model.layers[0].self_attn.q_proj, BitLinear)
    assert {module.scaling_mode for module in model.modules() if isinstance(module, BitLinear)} == {"row-mean"}


def test_prepare_qwen_for_block_cycling_accepts_boundary_exclusions():
    from examples.qwen_vram_smoke import prepare_qwen_for_block_cycling

    model = TinyQwen(layers=4)

    setup = prepare_qwen_for_block_cycling(
        model,
        use_checkpoint=False,
        lambda_value=1.0,
        lr=1e-3,
        inactive_lr=0.0,
        target_modules=("q_proj",),
        exclude_start_layers=1,
        exclude_end_layers=1,
    )

    assert setup.swapped_modules == 2
    assert len(setup.blocks) == 2
    assert not isinstance(model.model.layers[0].self_attn.q_proj, BitLinear)
    assert isinstance(model.model.layers[1].self_attn.q_proj, BitLinear)
    assert isinstance(model.model.layers[2].self_attn.q_proj, BitLinear)
    assert not isinstance(model.model.layers[3].self_attn.q_proj, BitLinear)


def test_target_modules_for_family_supports_fine_mlp_and_attention_hybrids():
    from examples.qwen_vram_smoke import target_modules_for_family

    assert target_modules_for_family("gate") == ("gate_proj",)
    assert target_modules_for_family("up") == ("up_proj",)
    assert target_modules_for_family("down") == ("down_proj",)
    assert target_modules_for_family("attention_gate") == ("gate_proj", "k_proj", "o_proj", "q_proj", "v_proj")
    assert target_modules_for_family("attention_up") == ("k_proj", "o_proj", "q_proj", "up_proj", "v_proj")
    assert target_modules_for_family("attention_down") == ("down_proj", "k_proj", "o_proj", "q_proj", "v_proj")
    assert target_modules_for_family("attention_gate_up") == (
        "gate_proj",
        "k_proj",
        "o_proj",
        "q_proj",
        "up_proj",
        "v_proj",
    )
    assert target_modules_for_family("attention_gate_down") == (
        "down_proj",
        "gate_proj",
        "k_proj",
        "o_proj",
        "q_proj",
        "v_proj",
    )
    assert target_modules_for_family("attention_up_down") == (
        "down_proj",
        "k_proj",
        "o_proj",
        "q_proj",
        "up_proj",
        "v_proj",
    )


def test_capture_and_restore_bitlinear_weights():
    from examples.qwen_vram_smoke import capture_bitlinear_weights, prepare_qwen_for_block_cycling, restore_bitlinear_weights

    model = TinyQwen(layers=1)
    prepare_qwen_for_block_cycling(
        model,
        use_checkpoint=False,
        lambda_value=0.0,
        lr=1e-3,
        inactive_lr=0.0,
    )
    original = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    snapshot = capture_bitlinear_weights(model)

    with torch.no_grad():
        model.model.layers[0].self_attn.q_proj.weight.add_(5.0)
    restore_bitlinear_weights(model, snapshot)

    assert torch.allclose(model.model.layers[0].self_attn.q_proj.weight, original)


def test_capture_and_restore_bitlinear_bias():
    from examples.qwen_vram_smoke import capture_bitlinear_weights, restore_bitlinear_weights

    model = nn.Sequential(BitLinear(2, 2, bias=True))
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        model[0].bias.copy_(torch.tensor([0.5, -0.5]))
    original_weight = model[0].weight.detach().clone()
    original_bias = model[0].bias.detach().clone()
    snapshot = capture_bitlinear_weights(model)

    with torch.no_grad():
        model[0].weight.add_(10.0)
        model[0].bias.add_(10.0)
    restore_bitlinear_weights(model, snapshot)

    assert torch.allclose(model[0].weight, original_weight)
    assert torch.allclose(model[0].bias, original_bias)


def test_choose_better_eval_checkpoint_prefers_recovery_then_loss():
    from examples.qwen_vram_smoke import choose_better_eval_checkpoint

    first = {"step": 1, "loss": 4.0, "recovered_zero_shot_regression_fraction": 0.5}
    better_recovery = {"step": 2, "loss": 4.5, "recovered_zero_shot_regression_fraction": 0.6}
    better_loss_tie = {"step": 3, "loss": 3.5, "recovered_zero_shot_regression_fraction": 0.6}

    assert choose_better_eval_checkpoint(None, first) is first
    assert choose_better_eval_checkpoint(first, better_recovery) is better_recovery
    assert choose_better_eval_checkpoint(better_recovery, better_loss_tie) is better_loss_tie


def test_generation_quality_selection_score_prefers_recall_then_f1_then_exact():
    from examples.qwen_vram_smoke import generation_quality_selection_score

    score = generation_quality_selection_score({
        "exact_substring_rate": 0.25,
        "avg_token_overlap_f1": 0.5,
        "avg_expected_token_recall": 0.75,
    })

    assert score == 1.5


def test_choose_better_eval_checkpoint_can_prioritize_generation_quality():
    from examples.qwen_vram_smoke import choose_better_eval_checkpoint

    lower_generation = {
        "step": 1,
        "loss": 3.0,
        "recovered_zero_shot_regression_fraction": 0.8,
        "generation_selection_score": 0.1,
    }
    better_generation = {
        "step": 2,
        "loss": 4.0,
        "recovered_zero_shot_regression_fraction": 0.5,
        "generation_selection_score": 0.4,
    }

    assert (
        choose_better_eval_checkpoint(lower_generation, better_generation, selection_metric="generation")
        is better_generation
    )


def test_build_text_batches_chunks_real_text_tokens():
    from examples.qwen_vram_smoke import build_text_batches

    class FakeTokenizer:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [int(part) for part in text.split()]}

    batches = build_text_batches(
        FakeTokenizer(),
        ["1 2 3", "4 5 6 7"],
        seq_len=3,
        max_batches=2,
        device=torch.device("cpu"),
    )

    assert batches.tolist() == [[1, 2, 3], [4, 5, 6]]


def test_build_text_batches_rejects_too_little_text():
    from examples.qwen_vram_smoke import build_text_batches

    class FakeTokenizer:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1, 2]}

    try:
        build_text_batches(FakeTokenizer(), ["tiny"], seq_len=4, max_batches=1, device=torch.device("cpu"))
    except ValueError as exc:
        assert "Not enough tokenized text" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_build_qa_sft_batches_masks_prompt_and_padding_labels():
    from examples.qwen_vram_smoke import build_qa_sft_batches

    class FakeTokenizer:
        eos_token_id = 99
        pad_token_id = 0

        def __call__(self, text, add_special_tokens=False):
            vocab = {
                "Question:": 1,
                "What": 2,
                "baseline?": 3,
                "Answer:": 4,
                "attention_gate": 5,
                "cached": 6,
            }
            return {"input_ids": [vocab[token] for token in text.split()]}

    records = [{"prompt": "What baseline?", "expected": "attention_gate cached"}]

    batches = build_qa_sft_batches(FakeTokenizer(), records, seq_len=8, max_batches=1, device=torch.device("cpu"))

    assert batches["input_ids"].tolist() == [[1, 2, 3, 4, 5, 6, 99, 0]]
    assert batches["labels"].tolist() == [[-100, -100, -100, -100, 5, 6, 99, -100]]


def test_build_mixed_lm_qa_sft_batches_interleaves_objectives():
    from examples.qwen_vram_smoke import build_mixed_lm_qa_sft_batches

    class FakeTokenizer:
        eos_token_id = 99
        pad_token_id = 0

        def __call__(self, text, add_special_tokens=False):
            vocab = {
                "1": 1,
                "2": 2,
                "3": 3,
                "4": 4,
                "5": 5,
                "6": 6,
                "Question:": 10,
                "What": 11,
                "baseline?": 12,
                "Answer:": 13,
                "attention_gate": 14,
            }
            return {"input_ids": [vocab[token] for token in text.split()]}

    batches = build_mixed_lm_qa_sft_batches(
        FakeTokenizer(),
        texts=["1 2 3 4 5 6"],
        records=[{"prompt": "What baseline?", "expected": "attention_gate"}],
        seq_len=6,
        max_batches=4,
        qa_ratio=0.5,
        device=torch.device("cpu"),
    )

    assert batches["input_ids"].tolist() == [
        [10, 11, 12, 13, 14, 99],
        [1, 2, 3, 4, 5, 6],
        [10, 11, 12, 13, 14, 99],
        [1, 2, 3, 4, 5, 6],
    ]
    assert batches["labels"].tolist() == [
        [-100, -100, -100, -100, 14, 99],
        [1, 2, 3, 4, 5, 6],
        [-100, -100, -100, -100, 14, 99],
        [1, 2, 3, 4, 5, 6],
    ]
    assert batches["distill_context_mask"].tolist() == [
        [True, True, True, True, False, False],
        [True, True, True, True, True, True],
        [True, True, True, True, False, False],
        [True, True, True, True, True, True],
    ]


def test_select_cyclic_training_batch_preserves_supervised_labels():
    from examples.qwen_vram_smoke import select_cyclic_training_batch

    pool = {
        "input_ids": torch.tensor([[1, 2], [3, 4], [5, 6]]),
        "labels": torch.tensor([[-100, 2], [-100, 4], [-100, 6]]),
    }

    input_ids, labels, indices = select_cyclic_training_batch(pool, step=1, batch_size=2)

    assert input_ids.tolist() == [[5, 6], [1, 2]]
    assert labels.tolist() == [[-100, 6], [-100, 2]]
    assert indices == [2, 0]


def test_select_training_batch_payload_preserves_distill_context_mask():
    from examples.qwen_vram_smoke import select_training_batch_payload

    pool = {
        "input_ids": torch.tensor([[1, 2], [3, 4], [5, 6]]),
        "labels": torch.tensor([[-100, 2], [-100, 4], [-100, 6]]),
        "distill_context_mask": torch.tensor([[True, False], [True, False], [False, True]]),
    }

    payload = select_training_batch_payload(pool, step=1, batch_size=2)

    assert payload["input_ids"].tolist() == [[5, 6], [1, 2]]
    assert payload["labels"].tolist() == [[-100, 6], [-100, 2]]
    assert payload["distill_context_mask"].tolist() == [[False, True], [True, False]]
    assert payload["indices"] == [2, 0]


def test_distillation_loss_respects_token_mask():
    from examples.qwen_vram_smoke import distillation_loss

    student = torch.tensor([[[3.0, 0.0], [0.0, 3.0]]])
    teacher = torch.tensor([[[0.0, 3.0], [0.0, 3.0]]])
    first_token_mask = torch.tensor([[True, False]])
    second_token_mask = torch.tensor([[False, True]])

    first_loss = distillation_loss(student, teacher, temperature=1.0, token_mask=first_token_mask)
    second_loss = distillation_loss(student, teacher, temperature=1.0, token_mask=second_token_mask)

    assert first_loss.item() > 2.0
    assert second_loss.item() < 1e-6


def test_load_eval_corpus_reads_jsonl_and_filters_splits(tmp_path):
    from examples.qwen_vram_smoke import corpus_prompt_records, corpus_texts_for_split, load_eval_corpus

    corpus_path = tmp_path / "corpus.jsonl"
    rows = [
        {"id": "train-text", "split": "train", "text": "Train document text."},
        {
            "id": "valid-prompt",
            "split": "validation",
            "prompt": "What is the baseline target?",
            "expected": "attention_gate with cached teacher distillation weight 2",
        },
        {"id": "test-text", "split": "test", "text": "Held-out test document."},
    ]
    corpus_path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    corpus = load_eval_corpus(corpus_path)

    assert [row["id"] for row in corpus] == ["train-text", "valid-prompt", "test-text"]
    assert corpus_texts_for_split(corpus, "train") == ["Train document text."]
    assert corpus_texts_for_split(corpus, "validation") == [
        "What is the baseline target?\nattention_gate with cached teacher distillation weight 2"
    ]
    assert corpus_prompt_records(corpus, "validation") == [rows[1]]


def test_load_eval_corpus_rejects_unknown_split(tmp_path):
    from examples.qwen_vram_smoke import load_eval_corpus

    corpus_path = tmp_path / "bad.jsonl"
    corpus_path.write_text(json.dumps({"id": "bad", "split": "dev", "text": "bad split"}), encoding="utf-8")

    try:
        load_eval_corpus(corpus_path)
    except ValueError as exc:
        assert "Unsupported corpus split" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_score_generation_text_reports_overlap_and_expected_recall():
    from examples.qwen_vram_smoke import score_generation_text

    score = score_generation_text(
        "The baseline is attention gate with cached teacher distill weight two.",
        "attention_gate cached teacher distillation weight 2",
    )

    assert score["exact_substring"] is False
    assert 0.5 < score["token_overlap_f1"] < 1.0
    assert 0.5 < score["expected_token_recall"] < 1.0
    assert score["generated_tokens"] > 0
    assert score["expected_tokens"] == 6


def test_score_generation_text_treats_exact_expected_substring_as_match():
    from examples.qwen_vram_smoke import score_generation_text

    score = score_generation_text(
        "Result: attention_gate cached teacher distillation weight 2 is the baseline.",
        "attention_gate cached teacher distillation weight 2",
    )

    assert score["exact_substring"] is True
    assert score["expected_token_recall"] == 1.0


def test_build_strided_text_batches_selects_interleaved_windows():
    from examples.qwen_vram_smoke import build_strided_text_batches

    class FakeTokenizer:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [int(part) for part in text.split()]}

    batches = build_strided_text_batches(
        FakeTokenizer(),
        ["0 1 2 3 4 5 6 7 8 9 10 11"],
        seq_len=2,
        max_batches=3,
        device=torch.device("cpu"),
        start_window=1,
        window_stride=2,
    )

    assert batches.tolist() == [[2, 3], [6, 7], [10, 11]]


def test_quality_gate_summary_reports_zero_shot_and_training_deltas():
    from examples.qwen_vram_smoke import quality_gate_summary

    summary = quality_gate_summary(reference_loss=2.0, zero_shot_loss=5.0, trained_loss=4.0)

    assert summary["zero_shot_loss_delta"] == 3.0
    assert summary["trained_loss_delta"] == 2.0
    assert summary["zero_shot_regressed_vs_reference"] is True
    assert summary["trained_beats_zero_shot"] is True
    assert summary["recovered_zero_shot_regression_fraction"] == 1 / 3


def test_parser_accepts_quality_smoke_mode():
    from examples.qwen_vram_smoke import build_parser

    args = build_parser().parse_args([
        "--mode",
        "quality-smoke",
        "--quality-text",
        "texts.txt",
        "--corpus-jsonl",
        "corpus.jsonl",
        "--train-split",
        "train",
        "--eval-split",
        "validation",
        "--generation-split",
        "test",
        "--generation-records",
        "4",
        "--checkpoint-selection",
        "generation",
        "--checkpoint-generation-split",
        "validation",
        "--checkpoint-generation-records",
        "2",
        "--checkpoint-max-new-tokens",
        "16",
        "--train-objective",
        "mixed-lm-qa-sft",
        "--mixed-qa-ratio",
        "0.5",
        "--distill-token-mode",
        "context",
    ])

    assert args.mode == "quality-smoke"
    assert args.quality_text == "texts.txt"
    assert args.corpus_jsonl == "corpus.jsonl"
    assert args.train_split == "train"
    assert args.eval_split == "validation"
    assert args.generation_split == "test"
    assert args.generation_records == 4
    assert args.checkpoint_selection == "generation"
    assert args.checkpoint_generation_split == "validation"
    assert args.checkpoint_generation_records == 2
    assert args.checkpoint_max_new_tokens == 16
    assert args.train_objective == "mixed-lm-qa-sft"
    assert args.mixed_qa_ratio == 0.5
    assert args.distill_token_mode == "context"


def test_json_safe_report_replaces_non_finite_floats():
    from examples.qwen_vram_smoke import json_safe_report

    safe = json_safe_report({"loss": math.nan, "nested": [math.inf, -math.inf, 1.5]})

    assert safe == {"loss": None, "nested": [None, None, 1.5]}


def test_select_cyclic_batch_uses_all_training_rows_with_wraparound():
    from examples.qwen_vram_smoke import select_cyclic_batch

    batches = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]])

    first, first_indices = select_cyclic_batch(batches, step=0, batch_size=2)
    second, second_indices = select_cyclic_batch(batches, step=1, batch_size=2)
    wrapped, wrapped_indices = select_cyclic_batch(batches, step=1, batch_size=3)

    assert first.tolist() == [[0, 1], [2, 3]]
    assert first_indices == [0, 1]
    assert second.tolist() == [[4, 5], [6, 7]]
    assert second_indices == [2, 3]
    assert wrapped.tolist() == [[6, 7], [0, 1], [2, 3]]
    assert wrapped_indices == [3, 0, 1]


def test_lambda_schedule_supports_named_curves():
    from examples.qwen_vram_smoke import lambda_schedule

    assert lambda_schedule(0, 5, 0.0, 1.0, "linear") == 0.0
    assert lambda_schedule(4, 5, 0.0, 1.0, "linear") == 1.0
    assert lambda_schedule(0, 5, 0.0, 1.0, "full-ternary") == 1.0
    assert lambda_schedule(2, 5, 0.0, 1.0, "hold-low-then-ramp") == 0.0
    assert lambda_schedule(4, 5, 0.0, 1.0, "hold-low-then-ramp") == 1.0
    assert math.isclose(lambda_schedule(2, 5, 0.0, 1.0, "cosine"), 0.5, abs_tol=1e-6)
    assert math.isclose(lambda_schedule(1, 5, 0.0, 1.0, "two-stage"), 0.25, abs_tol=1e-6)
    assert math.isclose(lambda_schedule(2, 5, 0.0, 1.0, "two-stage"), 0.5, abs_tol=1e-6)
    assert math.isclose(lambda_schedule(2, 5, 0.0, 1.0, "ramp-then-hold"), 1.0, abs_tol=1e-6)
    assert math.isclose(lambda_schedule(4, 5, 0.0, 1.0, "ramp-then-hold"), 1.0, abs_tol=1e-6)


def test_evaluate_lambda_curve_reports_recovery_at_multiple_lambdas():
    from examples.qwen_vram_smoke import evaluate_lambda_curve

    class FakeLossModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.probe = BitLinear(1, 1)

        def forward(self, input_ids, labels=None):
            loss = 2.0 + self.probe.lambda_t.float() * 4.0
            return SimpleNamespace(loss=loss)

    curve = evaluate_lambda_curve(
        FakeLossModel(),
        torch.tensor([[1, 2]]),
        lambdas=[0.0, 0.5, 1.0],
        reference_loss=2.0,
        zero_shot_loss=6.0,
    )

    assert [entry["lambda"] for entry in curve] == [0.0, 0.5, 1.0]
    assert [entry["loss"] for entry in curve] == [2.0, 4.0, 6.0]
    assert curve[0]["recovered_zero_shot_regression_fraction"] == 1.0
    assert curve[1]["recovered_zero_shot_regression_fraction"] == 0.5
    assert curve[2]["recovered_zero_shot_regression_fraction"] == 0.0


def test_distillation_loss_matches_teacher_with_temperature_scaling():
    from examples.qwen_vram_smoke import distillation_loss

    student_logits = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]])
    teacher_logits = torch.tensor([[[0.0, 2.0], [2.0, 0.0]]])

    loss = distillation_loss(student_logits, teacher_logits, temperature=2.0)

    per_token = torch.nn.functional.kl_div(
        torch.nn.functional.log_softmax(student_logits / 2.0, dim=-1),
        torch.nn.functional.softmax(teacher_logits / 2.0, dim=-1),
        reduction="none",
    ).sum(dim=-1)
    expected = per_token.mean() * 4.0
    assert torch.allclose(loss, expected)


def test_distillation_loss_rejects_non_positive_temperature():
    from examples.qwen_vram_smoke import distillation_loss

    try:
        distillation_loss(torch.zeros(1, 1, 2), torch.zeros(1, 1, 2), temperature=0.0)
    except ValueError as exc:
        assert "temperature" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_cached_teacher_logits_are_captured_once_and_reselected_by_row():
    from examples.qwen_vram_smoke import build_lambda0_teacher_cache, select_cached_teacher_logits

    class FakeTeacher(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, input_ids):
            self.calls += 1
            logits = input_ids.float().unsqueeze(-1).repeat(1, 1, 3)
            return SimpleNamespace(logits=logits)

    model = FakeTeacher()
    batches = torch.tensor([[1, 2], [3, 4], [5, 6]])

    cache = build_lambda0_teacher_cache(model, batches)
    selected = select_cached_teacher_logits(cache, [2, 0], torch.device("cpu"))

    assert model.calls == 3
    assert cache.shape == (3, 2, 3)
    assert torch.equal(selected[0], cache[2])
    assert torch.equal(selected[1], cache[0])


def test_parse_sweep_recipe_reads_overrides_and_defaults():
    from examples.qwen_vram_smoke import parse_sweep_recipe

    recipe = parse_sweep_recipe(
        "cosine28:schedule=cosine,steps=28,lr=0.0001,inactive_lr=0,batch_size=2,"
        "distill_weight=0.25,distill_temperature=2,distill_teacher_mode=cached-lambda0,"
        "generation_records=3,max_new_tokens=24,checkpoint_generation_records=2,checkpoint_max_new_tokens=16"
    )

    assert recipe["name"] == "cosine28"
    assert recipe["schedule"] == "cosine"
    assert recipe["steps"] == 28
    assert recipe["lr"] == 0.0001
    assert recipe["inactive_lr"] == 0.0
    assert recipe["batch_size"] == 2
    assert recipe["distill_weight"] == 0.25
    assert recipe["distill_temperature"] == 2.0
    assert recipe["distill_teacher_mode"] == "cached-lambda0"
    assert recipe["generation_records"] == 3
    assert recipe["max_new_tokens"] == 24
    assert recipe["checkpoint_generation_records"] == 2
    assert recipe["checkpoint_max_new_tokens"] == 16


def test_parser_accepts_sweep_mode_and_eval_lambdas():
    from examples.qwen_vram_smoke import build_parser

    args = build_parser().parse_args([
        "--mode",
        "sweep",
        "--eval-lambdas",
        "0,0.5,1",
        "--quality-split",
        "interleaved",
        "--scaling-mode",
        "row-mean",
        "--target-family",
        "mlp",
        "--eval-checkpoint-every",
        "28",
        "--restore-best-checkpoint",
        "--distill-weight",
        "0.4",
        "--distill-temperature",
        "3",
        "--distill-teacher-mode",
        "cached-lambda0",
        "--sweep-recipe",
        "hold56:schedule=ramp-then-hold,steps=56",
    ])

    assert args.mode == "sweep"
    assert args.eval_lambdas == "0,0.5,1"
    assert args.quality_split == "interleaved"
    assert args.scaling_mode == "row-mean"
    assert args.target_family == "mlp"
    assert args.eval_checkpoint_every == 28
    assert args.restore_best_checkpoint is True
    assert args.distill_weight == 0.4
    assert args.distill_temperature == 3.0
    assert args.distill_teacher_mode == "cached-lambda0"
    assert args.sweep_recipe == ["hold56:schedule=ramp-then-hold,steps=56"]


def test_swap_to_packed_2bit_linear_accepts_hybrid_targets():
    from examples.pack_qwen import dtype_from_name, dtype_to_name, normalize_target_modules, swap_to_packed_2bit_linear
    from neuro_symbolic import FusedPacked2BitLinear

    model = TinyQwen(layers=1)

    swapped = swap_to_packed_2bit_linear(model, target_modules=("gate_proj", "q_proj"))

    assert normalize_target_modules(("q_proj", "gate_proj")) == ("gate_proj", "q_proj")
    assert dtype_to_name(torch.bfloat16) == "bfloat16"
    assert dtype_from_name("bfloat16") is torch.bfloat16
    assert swapped == 2
    assert isinstance(model.model.layers[0].self_attn.q_proj, FusedPacked2BitLinear)
    assert isinstance(model.model.layers[0].mlp.gate_proj, FusedPacked2BitLinear)
    assert isinstance(model.model.layers[0].self_attn.k_proj, nn.Linear)
    assert isinstance(model.model.layers[0].mlp.up_proj, nn.Linear)


def test_hybrid_pack_parser_defaults_to_attention_gate_cached_teacher_baseline():
    from examples.qwen_hybrid_pack_smoke import build_parser

    args = build_parser().parse_args([])

    assert args.target_family == "attention_gate"
    assert args.distill_weight == 2.0
    assert args.distill_teacher_mode == "cached-lambda0"
    assert args.restore_best_checkpoint is True
    assert args.quantize_embeddings is False


def test_hybrid_pack_parser_accepts_corpus_generation_and_e8_compare_options():
    from examples.qwen_hybrid_pack_smoke import build_parser

    args = build_parser().parse_args([
        "--corpus-jsonl",
        "benchmarks/qwen_eval_corpus_v1.jsonl",
        "--train-split",
        "train",
        "--eval-split",
        "validation",
        "--generation-split",
        "test",
        "--generation-records",
        "5",
        "--checkpoint-selection",
        "generation",
        "--checkpoint-generation-split",
        "validation",
        "--checkpoint-generation-records",
        "4",
        "--checkpoint-max-new-tokens",
        "16",
        "--train-objective",
        "mixed-lm-qa-sft",
        "--mixed-qa-ratio",
        "0.5",
        "--distill-token-mode",
        "context",
        "--max-new-tokens",
        "24",
        "--compare-e8-embeddings",
        "--e8-pack-out",
        "artifacts/e8.pt",
        "--exclude-start-layers",
        "2",
        "--exclude-end-layers",
        "2",
    ])

    assert args.corpus_jsonl == "benchmarks/qwen_eval_corpus_v1.jsonl"
    assert args.train_split == "train"
    assert args.eval_split == "validation"
    assert args.generation_split == "test"
    assert args.generation_records == 5
    assert args.checkpoint_selection == "generation"
    assert args.checkpoint_generation_split == "validation"
    assert args.checkpoint_generation_records == 4
    assert args.checkpoint_max_new_tokens == 16
    assert args.train_objective == "mixed-lm-qa-sft"
    assert args.mixed_qa_ratio == 0.5
    assert args.distill_token_mode == "context"
    assert args.max_new_tokens == 24
    assert args.compare_e8_embeddings is True
    assert args.e8_pack_out == "artifacts/e8.pt"
    assert args.exclude_start_layers == 2
    assert args.exclude_end_layers == 2


def test_validate_heldout_training_args_requires_corpus_for_long_runs():
    from examples.qwen_hybrid_pack_smoke import validate_heldout_training_args

    args = SimpleNamespace(
        steps=168,
        corpus_jsonl=None,
        train_split="train",
        eval_split="validation",
        eval_checkpoint_every=28,
        restore_best_checkpoint=True,
        checkpoint_selection="generation",
        checkpoint_generation_records=4,
    )

    try:
        validate_heldout_training_args(args)
    except ValueError as exc:
        assert "--corpus-jsonl" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_validate_heldout_training_args_rejects_same_train_and_eval_split():
    from examples.qwen_hybrid_pack_smoke import validate_heldout_training_args

    args = SimpleNamespace(
        steps=168,
        corpus_jsonl="benchmarks/qwen_eval_corpus_v1.jsonl",
        train_split="train",
        eval_split="train",
        eval_checkpoint_every=28,
        restore_best_checkpoint=True,
        checkpoint_selection="generation",
        checkpoint_generation_records=4,
    )

    try:
        validate_heldout_training_args(args)
    except ValueError as exc:
        assert "different split" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_validate_heldout_training_args_requires_eval_checkpoint_restore():
    from examples.qwen_hybrid_pack_smoke import validate_heldout_training_args

    args = SimpleNamespace(
        steps=168,
        corpus_jsonl="benchmarks/qwen_eval_corpus_v1.jsonl",
        train_split="train",
        eval_split="validation",
        eval_checkpoint_every=0,
        restore_best_checkpoint=False,
        checkpoint_selection="generation",
        checkpoint_generation_records=4,
    )

    try:
        validate_heldout_training_args(args)
    except ValueError as exc:
        assert "eval checkpoint" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_validate_heldout_training_args_allows_short_fixture_runs_without_corpus():
    from examples.qwen_hybrid_pack_smoke import validate_heldout_training_args

    args = SimpleNamespace(
        steps=112,
        corpus_jsonl=None,
        train_split="train",
        eval_split="validation",
        eval_checkpoint_every=28,
        restore_best_checkpoint=True,
    )

    validate_heldout_training_args(args)


def test_validate_heldout_training_args_rejects_loss_only_long_runs():
    from examples.qwen_hybrid_pack_smoke import validate_heldout_training_args

    args = SimpleNamespace(
        steps=168,
        corpus_jsonl="benchmarks/qwen_eval_corpus_v1.jsonl",
        train_split="train",
        eval_split="validation",
        eval_checkpoint_every=28,
        restore_best_checkpoint=True,
        checkpoint_selection="recovery",
        checkpoint_generation_records=4,
    )

    try:
        validate_heldout_training_args(args)
    except ValueError as exc:
        assert "generation" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_validate_heldout_training_args_requires_generation_records_for_long_runs():
    from examples.qwen_hybrid_pack_smoke import validate_heldout_training_args

    args = SimpleNamespace(
        steps=168,
        corpus_jsonl="benchmarks/qwen_eval_corpus_v1.jsonl",
        train_split="train",
        eval_split="validation",
        eval_checkpoint_every=28,
        restore_best_checkpoint=True,
        checkpoint_selection="generation",
        checkpoint_generation_records=0,
    )

    try:
        validate_heldout_training_args(args)
    except ValueError as exc:
        assert "generation" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_eval_corpus_builder_emits_valid_records_across_all_splits():
    from examples.qwen_eval_corpus import DEFAULT_PROMPT_RECORDS, build_corpus_records

    source_texts = {
        "doc_a.md": " ".join(f"alpha{i}" for i in range(180)),
        "doc_b.md": " ".join(f"beta{i}" for i in range(180)),
    }
    prompt_records = [
        {"category": "baseline", "prompt": f"Prompt {i}?", "expected": f"Expected answer {i}"}
        for i in range(60)
    ]

    records = build_corpus_records(
        source_texts,
        prompt_records=prompt_records,
        target_words=24,
        stride_words=18,
        train_prompt_augmentations=8,
    )

    assert len(DEFAULT_PROMPT_RECORDS) >= 60
    assert {"train", "validation", "test"} <= {row["split"] for row in records}
    assert any(row.get("prompt") and row.get("expected") for row in records)
    prompt_counts = {
        split: sum(1 for row in records if row.get("prompt") and row["split"] == split)
        for split in ("train", "validation", "test")
    }
    assert prompt_counts["train"] >= 300
    assert prompt_counts["validation"] >= 10
    assert prompt_counts["test"] >= 10
    assert not any(
        row["split"] != "train" and str(row["id"]).startswith("qa-aug-")
        for row in records
    )
    assert all(row["id"] and row["split"] and row["category"] for row in records)


def test_eval_corpus_builder_can_disable_train_prompt_augmentation():
    from examples.qwen_eval_corpus import build_corpus_records

    prompt_records = [
        {"category": "baseline", "prompt": f"Prompt {i}?", "expected": f"Expected answer {i}"}
        for i in range(10)
    ]

    records = build_corpus_records(
        {"doc.md": " ".join(f"alpha{i}" for i in range(100))},
        prompt_records=prompt_records,
        target_words=24,
        stride_words=24,
        train_prompt_augmentations=0,
    )

    assert not any(str(row["id"]).startswith("qa-aug-") for row in records)


def test_eval_corpus_parser_supports_heldout_natural_qa_alias():
    from examples.qwen_eval_corpus import build_parser

    args = build_parser().parse_args(["--include-heldout-natural-qa"])

    assert args.include_natural_qa is True
    assert args.natural_qa_val_count == 8


def test_eval_corpus_parser_supports_natural_qa_test_holdout():
    from examples.qwen_eval_corpus import build_parser

    args = build_parser().parse_args([
        "--include-natural-qa",
        "--natural-qa-val-count",
        "8",
        "--natural-qa-test-count",
        "16",
    ])

    assert args.include_natural_qa is True
    assert args.natural_qa_val_count == 8
    assert args.natural_qa_test_count == 16


def test_qwen_corpus_defaults_point_to_v4_gate():
    from examples.qwen_adapter_smoke import build_parser as build_adapter_parser
    from examples.qwen_baseline_compare import build_parser as build_baseline_parser
    from examples.qwen_eval_corpus import build_parser as build_corpus_parser

    assert build_corpus_parser().parse_args([]).out == "benchmarks/qwen_eval_corpus_v4.jsonl"
    assert build_adapter_parser().parse_args([]).corpus_jsonl == "benchmarks/qwen_eval_corpus_v4.jsonl"
    assert build_baseline_parser().parse_args([]).corpus_jsonl == "benchmarks/qwen_eval_corpus_v4.jsonl"


def test_augmented_natural_qa_records_can_hold_out_validation_and_test():
    from examples.qwen_eval_corpus import augmented_natural_qa_records

    records = [
        {"category": "science", "prompt": "Prompt A?", "expected": "Answer A."},
        {"category": "math", "prompt": "Prompt B?", "expected": "Answer B."},
        {"category": "geo", "prompt": "Prompt C?", "expected": "Answer C."},
        {"category": "history", "prompt": "Prompt D?", "expected": "Answer D."},
    ]

    rows = augmented_natural_qa_records(
        records,
        augmentations_per_record=2,
        val_count=1,
        test_count=2,
    )

    split_counts = {
        split: sum(1 for row in rows if row["split"] == split)
        for split in ("train", "validation", "test")
    }
    assert split_counts == {"train": 3, "validation": 1, "test": 2}
    assert [row["id"] for row in rows if row["split"] == "validation"] == ["nat-0000-science"]
    assert [row["id"] for row in rows if row["split"] == "test"] == ["nat-0001-math", "nat-0002-geo"]
    assert all(not str(row["id"]).startswith("nat-aug-") for row in rows if row["split"] != "train")


def test_eval_corpus_builder_rejects_negative_natural_qa_counts():
    from examples.qwen_eval_corpus import augmented_natural_qa_records

    records = [
        {"category": "science", "prompt": "What is H2O?", "expected": "Water."},
    ]

    try:
        augmented_natural_qa_records(records, augmentations_per_record=-1)
    except ValueError as exc:
        assert "augmentations_per_record" in str(exc)
    else:
        raise AssertionError("expected ValueError for negative augmentations_per_record")

    try:
        augmented_natural_qa_records(records, val_count=-1)
    except ValueError as exc:
        assert "val_count" in str(exc)
    else:
        raise AssertionError("expected ValueError for negative val_count")

    try:
        augmented_natural_qa_records(records, test_count=-1)
    except ValueError as exc:
        assert "test_count" in str(exc)
    else:
        raise AssertionError("expected ValueError for negative test_count")


def test_baseline_compare_summarizes_success_and_failure_results():
    from examples.qwen_baseline_compare import summarize_baseline_results

    summary = summarize_baseline_results(
        [
            {
                "name": "full-bfloat16",
                "status": "ok",
                "peak_allocated_mb": 2048.0,
                "generation_quality": {"exact_substring_rate": 0.25, "avg_token_overlap_f1": 0.5},
            },
            {"name": "bitsandbytes-8bit", "status": "error", "error": "not supported on this GPU"},
        ]
    )

    assert summary["successful"] == 1
    assert summary["failed"] == 1
    assert summary["best_generation"]["name"] == "full-bfloat16"
    assert summary["lowest_peak_mb"]["name"] == "full-bfloat16"


def test_adapter_smoke_parser_accepts_mixed_objective_and_adapter_options():
    from examples.qwen_adapter_smoke import build_parser

    args = build_parser().parse_args([
        "--corpus-jsonl",
        "benchmarks/qwen_eval_corpus_v1.jsonl",
        "--train-objective",
        "mixed-lm-qa-sft",
        "--mixed-qa-ratio",
        "0.75",
        "--adapter-rank",
        "8",
        "--adapter-alpha",
        "16",
        "--distill-token-mode",
        "context",
    ])

    assert args.train_objective == "mixed-lm-qa-sft"
    assert args.mixed_qa_ratio == 0.75
    assert args.adapter_rank == 8
    assert args.adapter_alpha == 16
    assert args.distill_token_mode == "context"


def test_eval_corpus_builder_rejects_too_few_records():
    from examples.qwen_eval_corpus import assert_min_records

    try:
        assert_min_records([{"id": "one"}], minimum=2)
    except ValueError as exc:
        assert "too small" in str(exc)
    else:
        raise AssertionError("expected ValueError")
