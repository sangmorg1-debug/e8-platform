# Validation Reports

Each file here is a dated snapshot of actual execution evidence against
`docs/E8_VALIDATION_PLAN.md`'s gates — test counts, commit state, platform,
benchmark numbers. Reports are never edited after being written; a new run
gets a new file (`validation_report_YYYY-MM-DD.md`, with a `_2`/`_3` suffix
for same-day re-runs).

This directory did not exist before the Phase III.5 continuation of the
compiler-platform audit — execution evidence had previously been embedded
directly inside the normative validation plan document, which meant the
plan accumulated stale dated numbers every time it was updated.

## Template

```markdown
# E8 Validation Report — <date>

## Environment
- Commit: <git hash, or "uncommitted working tree on top of <hash>">
- Platform: <OS, Python version>
- GPU: <if relevant>

## Test Results
- `pytest tests/`: <N passed, M failed, duration>
- `python scripts/corpus_conformance.py --all`: <pass/fail per corpus>

## Gate-by-Gate Status
<copy the Release Gates table from E8_VALIDATION_PLAN.md, filling in PASS/FAIL/N-A for this run>

## Benchmark Numbers (if regenerated this run)
<link to e8-bench/results/*.json used>

## Known Issues at This Snapshot
<anything found but not yet fixed>
```
