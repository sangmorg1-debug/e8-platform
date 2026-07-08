from e8_runtime.backend import BaseBackend, VerificationBackend, ExecutionBackend
from e8_runtime.telemetry import TelemetryManager
from e8_runtime.reference import ReferenceRuntime, AmbiguousTransitionError
from e8_runtime.streaming import StreamingRuntime, StreamStatus
from e8_runtime.tokenizer_bridge import TokenizerBridge, TokenizedExecutionBackend
from e8_runtime.gpu_backend import GPUTokenMaskCache

# Note: e8_runtime.logits_processor.E8ConstrainedLogitsProcessor is NOT
# re-exported here because it hard-imports `transformers`, which is an
# optional extra (`pip install .[tokenizer]`), not a core dependency of this
# package. Import it directly: `from e8_runtime.logits_processor import
# E8ConstrainedLogitsProcessor`.

__all__ = [
    "BaseBackend",
    "VerificationBackend",
    "ExecutionBackend",
    "TelemetryManager",
    "ReferenceRuntime",
    "AmbiguousTransitionError",
    "StreamingRuntime",
    "StreamStatus",
    "TokenizerBridge",
    "TokenizedExecutionBackend",
    "GPUTokenMaskCache",
]
