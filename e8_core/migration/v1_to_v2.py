from typing import Tuple, Dict, Any
from e8_core.artifact_builder import ArtifactBuilder

def migrate_v1_to_v2(bytecode: bytes) -> Tuple[bytes, Dict[str, Any]]:
    # Loads bytecode using v1 layout, updates capability versions, bumps artifact version metadata, and rebuilds binary
    ir, metadata = ArtifactBuilder.load_binary(bytecode)
    
    # Perform migration adjustments
    metadata["artifact_version"] = 2
    if "capabilities" in metadata:
        # Bumping Capability Schema Version to 2
        metadata["capabilities"]["schema_version"] = "2"
        
    # Rebuild using ArtifactBuilder
    new_bytecode, new_manifest = ArtifactBuilder.build_binary(ir, metadata)
    return new_bytecode, new_manifest
