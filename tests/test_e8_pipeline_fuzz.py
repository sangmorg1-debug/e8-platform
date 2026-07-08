"""Real end-to-end pipeline fuzzing (see e8_cli/pipeline_fuzzer.py for the
honest scope note on what "isomorphic round-trip compilation check" means
here -- data-level isomorphism against exported text, not invoking an
external C++/Rust/TS toolchain)."""
from e8_cli.pipeline_fuzzer import run_pipeline_fuzz


def test_pipeline_fuzz_full_chain_no_failures():
    # Kept small for CI speed; scripts/ can run a much larger sweep ad hoc.
    result = run_pipeline_fuzz(iterations=100, seed=1234)
    assert result.failures == 0, "\n".join(result.failure_details)
