import sys
from typing import Tuple, Dict, Any
from e8_core.artifact_builder import ArtifactBuilder
from e8_core.migration.registry import MIGRATION_REGISTRY, get_migration_path
from e8_core.errors import ArtifactError

def migrate_bytecode(bytecode: bytes, target_version: int) -> Tuple[bytes, Dict[str, Any]]:
    # Loads header to find original version
    if len(bytecode) < 104:
        raise ArtifactError("Bytecode is truncated or corrupted.")
        
    _, metadata = ArtifactBuilder.load_binary(bytecode)
    current_version = metadata.get("artifact_version", 1)
    
    if current_version == target_version:
        print(f"Artifact is already at target version {target_version}. No migration needed.")
        return bytecode, metadata
        
    if current_version > target_version:
        raise ArtifactError(f"Cannot downgrade artifact from version {current_version} to {target_version}")
        
    path = get_migration_path(current_version, target_version)
    print(f"Chaining migrations: {' -> '.join(str(step[1]) for step in path)}")
    
    current_bytecode = bytecode
    last_manifest = metadata
    
    for step in path:
        migrator = MIGRATION_REGISTRY[step]
        print(f"Executing migration step {step[0]} to {step[1]}...")
        current_bytecode, last_manifest = migrator(current_bytecode)
        
    return current_bytecode, last_manifest
