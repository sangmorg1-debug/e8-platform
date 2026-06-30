# Project N Unified Scorecard & Claims Report Card

This document aggregates verified quality and resource metrics for Project N's compressed representations across classification and chatbot generation tasks.

## Executive Claims Summary
> **Wording for Public Release:** Project N is an experimental low-VRAM model-compression and adaptation lab. It has mechanically verified Qwen3-0.6B surgery, block-cycled training under a 6GB budget, compact ternary packing prototypes, and public benchmark harnesses for constrained answer selection. Current ternary free-generation quality still trails NF4, so the strongest validated direction is constrained selection and systems-level compression research rather than a release-quality compressed chatbot.

---

## 1. Public Closed-Label Benchmark: TREC-QC (Coarse)

| Method | Validation Accuracy | Test Accuracy | Test Top-3 Accuracy | Peak Allocated VRAM |
|---|:---:|:---:|:---:|:---:|
| TF-IDF + Logistic Regression (Baseline) | 0.7567 | 0.8400 | n/a | n/a |
| Compressed Qwen Gate Hidden State + Selector Head | 0.7200 | 0.8020 | 0.9440 | 2352.39 MB |
| NF4 Qwen Hidden State + Selector Head | 0.8133 | 0.9200 | 0.9840 | 2352.39 MB |
| -> Pairwise TF-IDF Reranker (rank-aware) | 0.8167 | 0.8560 | n/a | n/a |
| -> Pairwise TF-IDF Reranker (no-rank) | 0.3767 | 0.4980 | n/a | n/a |
| -> Pairwise TF-IDF Reranker (no-rank, validation-margin) | 0.8167 | 0.8560 | n/a | n/a |
| -> Multiclass TF-IDF constrained to top-3 | 0.7633 | 0.8460 | n/a | n/a |
| -> MiniLM Multiclass constrained to top-3 | 0.7767 | 0.9040 | n/a | n/a |

---

## 2. Public Closed-Label Benchmark: AG News

| Method | Validation Accuracy | Test Accuracy | Test Top-3 Accuracy | Peak Allocated VRAM |
|---|:---:|:---:|:---:|:---:|
| TF-IDF + Logistic Regression (Baseline) | 0.8000 | 0.8390 | n/a | n/a |
| Compressed Qwen Gate Hidden State + Selector Head | 0.7200 | 0.7840 | 0.9740 | 2352.39 MB |
| NF4 Qwen Hidden State + Selector Head | 0.7950 | 0.8250 | 0.9850 | 2352.39 MB |

---

## Selector/Reranker Product Benchmark Matrix

This matrix is generated from the reusable selector product benchmark. Rows marked `not_evaluated` are ready for a future GPU selector probe, not completed compressed-model claims.

| Dataset | Method | Val Top-1 | Val Top-3 | Test Top-1 | Test Top-3 | Peak VRAM | Source |
|---|---|---:|---:|---:|---:|---:|---|
| dbpedia-14 | tfidf-logreg | 0.9314 | 0.9886 | 0.8943 | 0.9714 | n/a | computed |
| dbpedia-14 | minilm-logreg:sentence-transformers/all-MiniLM-L6-v2 | 0.9400 | 0.9971 | 0.8471 | 0.9929 | n/a | computed |
| dbpedia-14 | compressed-qwen-selector | 0.8771 | 0.9600 | 0.7757 | 0.9257 | 2368.64 MB | E:\N\.worktrees\qwen-small-first-release-gate\artifacts\production_constrained_selector_dbpedia_14.json |
| dbpedia-14 | nf4-qwen-selector | n/a | n/a | n/a | n/a | n/a | not_evaluated |
| emotion | tfidf-logreg | 0.5140 | 0.8450 | 0.5060 | 0.8500 | n/a | computed |
| emotion | minilm-logreg:sentence-transformers/all-MiniLM-L6-v2 | 0.5570 | 0.9005 | 0.5600 | 0.9040 | n/a | computed |
| emotion | compressed-qwen-selector | 0.4065 | 0.7630 | 0.3920 | 0.7580 | 2368.64 MB | E:\N\.worktrees\qwen-small-first-release-gate\artifacts\production_constrained_selector_emotion.json |
| emotion | nf4-qwen-selector | n/a | n/a | n/a | n/a | n/a | not_evaluated |
| rotten-tomatoes | tfidf-logreg | 0.6782 | 1.0000 | 0.6880 | 1.0000 | n/a | computed |
| rotten-tomatoes | minilm-logreg:sentence-transformers/all-MiniLM-L6-v2 | 0.7702 | 1.0000 | 0.7460 | 1.0000 | n/a | computed |
| rotten-tomatoes | compressed-qwen-selector | 0.8002 | 1.0000 | 0.7500 | 1.0000 | 2368.64 MB | E:\N\.worktrees\qwen-small-first-release-gate\artifacts\production_constrained_selector_rotten_tomatoes.json |
| rotten-tomatoes | nf4-qwen-selector | n/a | n/a | n/a | n/a | n/a | not_evaluated |

---

## Selector Release Gate

**Gate Status: PASS**

| Dataset | Status | Failed Checks |
|---|---|---|
| dbpedia-14 | PASS | - |
| emotion | PASS | - |
| rotten-tomatoes | PASS | - |

---

## Native Ternary External-Corpus Transfer Check

This evaluates the existing TinyStories-trained native ternary checkpoint family on an external corpus. It is an evaluation-only transfer check, not a broader pretraining run.

| Model | External PPL | Peak VRAM | Readout |
|---|---:|---:|---|
| Branch A alone | 1310.3313 | 2366.00 MB | poor transfer |
| Branch B alone | 1150.2068 | 2366.00 MB | poor transfer |
| SLERP merge | 1223.8903 | 2366.00 MB | poor transfer |
| Scale-aware SLERP merge | 1220.9327 | 2366.00 MB | poor transfer |
| DARE-TIES merge | 1163.2114 | 2366.00 MB | poor transfer |

Best external result: `Branch B alone` at PPL `1150.2068`.

---

## 3. Compressed Chatbot Release Gate Verification

**Gate Status: FAIL**

| Metric Check | Status | Required Threshold | Candidate Value |
|---|---|---|---|
| avg_token_overlap_f1 | PASS | >= 0.06593750000000001 | 0.117350 |
| avg_expected_token_recall | PASS | >= 0.05539682539682539 | 0.149178 |
| exact_nonzero | FAIL | >= 0.0 | 0.000000 |
| repetition_2gram | PASS | <= 0.1 | 0.000000 |
| repetition_3gram | PASS | <= 0.1 | 0.000000 |
| max_gzip_ratio | PASS | <= 4.5 | 0.873239 |
| vram_peak_allocated_mb | PASS | <= 6144.0 | 1618.603516 |
| avg_semantic_similarity | PASS | >= 0.19102511405944825 | 0.251508 |

---

## 4. Synthetic Pack-Only Quantizer Proxy

These rows compare Sherry packing with lightweight synthetic NF4/GPTQ/AWQ-style proxies on tensors. They are not real NF4/GPTQ/AWQ kernel benchmarks and should not be used as production baseline claims.

| Format | Bits/Param | Size (KB) | Reconstruction MSE | Cosine Similarity | Dequant/Quant Time (ms) |
|---|---|---|---|---|---|
| sherry_1.25bit | 1.25 | 640.00 | 0.284670 | 0.845804 | 5.36 |
| nf4 | 4.00 | 2048.00 | 0.020012 | 0.990093 | 34.69 |
| gptq_4bit | 4.00 | 2048.00 | 0.013741 | 0.993194 | 8.04 |
| gptq_3bit | 3.00 | 1536.00 | 0.074831 | 0.964612 | 0.87 |
| awq_4bit | 4.00 | 2048.00 | 0.087322 | 0.958475 | 14.70 |

---

## 5. Structured Token Constraint Generation (E8 Diagnostic Sampler)

This measures a constrained decoding harness. Treat grammar success as evidence for token constraints, not as proof that E8 snapping alone improves unconstrained generation.

| Mode | Avg Latency (ms) | Latency/Token (ms) | Grammar Success Rate (%) | Peak VRAM | Sample Sequence |
|---|---|---|---|---|---|
| e8_constrained | 567.72 | 56.77 | 100.0% | 932.65 MB | `l2l2l2l2l2` |
| unconstrained | 571.24 | 57.12 | 50.0% | n/a | ` now in a format that can be used by the` |

**Weyl Safety Reflection Boundary Cross Check:**
- Is unsafe before reflection: **True**
- Is unsafe after reflection: **False**

---

## 6. Federated QAT Client-Server Scaling

| Clients | Initial Val Loss | Final Val Loss | Loss Trajectory | Bandwidth Saved (%) | Transmitted (MB) | Saved (MB) |
|---|---|---|---|---|---|---|
| 2 | 10.6109 | 9.9776 | 10.611 -> 10.422 -> 10.259 -> 9.978 | 95.0% | 0.84 | 16.03 |
| 4 | 10.6109 | 9.8459 | 10.611 -> 10.441 -> 10.138 -> 9.846 | 95.0% | 1.69 | 32.06 |

---

## 7. E8 Activation Reflection Runtime Diagnostic

This section reports how often a synthetic activation boundary triggers reflection. It is not a content-safety benchmark.

| Prompts Count | Avg Safety Reflection Rate | Total Run Time (ms) | Sample Safety-Constrained Generation |
|---|---|---|---|
| 15 | 59.3% | 16464.20 | ` The results are quite similar except that the ternary` |

---

## 8. Structured JSON Sampler (Token Mask With E8 Diagnostics)

JSON validity comes from deterministic state-machine token masks. E8 coordinate data is diagnostic/fallback information unless a separate mask-only ablation is reported.

| Mode | JSON Parse Success Rate (%) | Avg Generation Time (ms) | Sample Sequence |
|---|---|---|---|
| e8_constrained | 100.0% | 378.71 | `{ "name" :1}` |
| unconstrained | 0.0% | 369.03 | `stored in a pandas dataframe. The` |

---

## 9. Matched Baseline Evaluation (Same-Context Split & Prompts)

This section compares full-precision (FP16/bfloat16), bitsandbytes 4-bit NF4, and our ternary/2-bit compressed adapter models on the same held-out validation dataset split under identical generation prompts and evaluation metrics.

| Model Name | Peak VRAM | Perplex/Loss | Generation F1 | Semantic Similarity | Status |
|---|---|---|---|---|---|
| full-bfloat16 | 1273.15 MB | 5.8155 | 0.1756 | 0.4405 | OK |
| bitsandbytes-4bit-nf4 | 1345.97 MB | 5.8490 | 0.1658 | 0.3774 | OK |
| adapter-block-cycling-packed2.0 | 1610.04 MB | 7.1530 | 0.0754 | 0.0529 | OK |

