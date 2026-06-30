# Selector/Reranker Product Benchmark

This report compares selector-oriented product surfaces across public closed-label datasets. Compressed/NF4 Qwen rows are included when matching selector artifacts exist; otherwise they are explicitly marked `not_evaluated`.

| Dataset | Method | Val Top-1 | Val Top-K | Test Top-1 | Test Top-K | Peak VRAM | Source |
|---|---|---:|---:|---:|---:|---:|---|
| dbpedia-14 | tfidf-logreg | 0.9314 | 0.9886 | 0.8943 | 0.9714 | - | computed |
| dbpedia-14 | minilm-logreg:sentence-transformers/all-MiniLM-L6-v2 | 0.9400 | 0.9971 | 0.8471 | 0.9929 | - | computed |
| dbpedia-14 | compressed-qwen-selector | 0.8771 | 0.9600 | 0.7757 | 0.9257 | 2368.64 MB | E:\N\.worktrees\qwen-small-first-release-gate\artifacts\production_constrained_selector_dbpedia_14.json |
| dbpedia-14 | nf4-qwen-selector | - | - | - | - | - | not_evaluated |
| emotion | tfidf-logreg | 0.5140 | 0.8450 | 0.5060 | 0.8500 | - | computed |
| emotion | minilm-logreg:sentence-transformers/all-MiniLM-L6-v2 | 0.5570 | 0.9005 | 0.5600 | 0.9040 | - | computed |
| emotion | compressed-qwen-selector | 0.4065 | 0.7630 | 0.3920 | 0.7580 | 2368.64 MB | E:\N\.worktrees\qwen-small-first-release-gate\artifacts\production_constrained_selector_emotion.json |
| emotion | nf4-qwen-selector | - | - | - | - | - | not_evaluated |
| rotten-tomatoes | tfidf-logreg | 0.6782 | 1.0000 | 0.6880 | 1.0000 | - | computed |
| rotten-tomatoes | minilm-logreg:sentence-transformers/all-MiniLM-L6-v2 | 0.7702 | 1.0000 | 0.7460 | 1.0000 | - | computed |
| rotten-tomatoes | compressed-qwen-selector | 0.8002 | 1.0000 | 0.7500 | 1.0000 | 2368.64 MB | E:\N\.worktrees\qwen-small-first-release-gate\artifacts\production_constrained_selector_rotten_tomatoes.json |
| rotten-tomatoes | nf4-qwen-selector | - | - | - | - | - | not_evaluated |

## Readout

The selector/reranker wedge is the near-term product path only where compressed hidden-state selector artifacts are measured. Measured rows still need the selector release gate before they can support a product-quality claim. Rows marked `not_evaluated`, when present, are pending evidence rather than completed compressed-model claims.
