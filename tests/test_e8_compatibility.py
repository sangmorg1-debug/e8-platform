import pytest
import os
from e8_core.artifact_builder import ArtifactBuilder

def test_compatibility_golden_load():
    golden_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../e8-bench/golden/json_boolean.e8c"))
    assert os.path.exists(golden_path), "Golden reference artifact not found."
    
    with open(golden_path, "rb") as f:
        bytecode = f.read()
        
    ir, metadata = ArtifactBuilder.load_binary(bytecode)
    
    # Assert crucial structures parse successfully across versions
    assert ir.version == 1
    assert "compiler_version" in metadata
    assert len(ir.states) > 0
    assert len(ir.transitions) > 0
