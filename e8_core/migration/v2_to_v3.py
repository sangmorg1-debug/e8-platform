from typing import Tuple, Dict, Any
from e8_core.artifact_builder import ArtifactBuilder

def migrate_v2_to_v3(bytecode: bytes) -> Tuple[bytes, Dict[str, Any]]:
    ir, metadata = ArtifactBuilder.load_binary(bytecode)
    metadata["artifact_version"] = 3
    if "capabilities" in metadata:
        metadata["capabilities"]["schema_version"] = "3"
    new_bytecode, new_manifest = ArtifactBuilder.build_binary(ir, metadata)
    return new_bytecode, new_manifest
