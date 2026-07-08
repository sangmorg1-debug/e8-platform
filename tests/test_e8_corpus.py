"""
Corpus conformance tests for the immutable Corpus-000N identifiers declared
in RELEASE.md. Before this file (and scripts/corpus_conformance.py,
e8-bench/corpus/Corpus-000N/), those IDs were prose only -- no directory, no
manifest, no golden hash, and no test anywhere actually checked conformance
against them.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import pytest
from corpus_conformance import check_corpus, all_corpus_ids


@pytest.mark.parametrize("corpus_id", all_corpus_ids())
def test_corpus_conforms_to_golden_hashes(corpus_id):
    results = check_corpus(corpus_id)
    assert results, f"{corpus_id} has no entries"
    failures = [(name, detail) for name, ok, detail in results if not ok]
    assert not failures, f"{corpus_id} conformance failures: {failures}"


def test_frozen_corpora_reject_regeneration():
    from corpus_conformance import load_manifest, regenerate_corpus
    for corpus_id in all_corpus_ids():
        manifest = load_manifest(corpus_id)
        if manifest.get("frozen"):
            with pytest.raises(RuntimeError, match="frozen"):
                regenerate_corpus(corpus_id)
