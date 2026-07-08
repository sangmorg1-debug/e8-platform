from typing import Callable, Dict, Tuple, Any
from e8_core.migration.v1_to_v2 import migrate_v1_to_v2
from e8_core.migration.v2_to_v3 import migrate_v2_to_v3
from e8_core.errors import ArtifactError

# Maps (from_version, to_version) to migration translation functions
MIGRATION_REGISTRY: Dict[Tuple[int, int], Callable[[bytes], Tuple[bytes, Dict[str, Any]]]] = {
    (1, 2): migrate_v1_to_v2,
    (2, 3): migrate_v2_to_v3
}

def get_migration_path(from_ver: int, to_ver: int) -> list:
    # Resolves a path of chained version jumps (e.g. from 1 to 3 -> [(1, 2), (2, 3)])
    path = []
    current = from_ver
    while current < to_ver:
        next_ver = current + 1
        if (current, next_ver) in MIGRATION_REGISTRY:
            path.append((current, next_ver))
            current = next_ver
        else:
            raise ArtifactError(f"No registered migration path from version {current} to {next_ver}")
    return path
