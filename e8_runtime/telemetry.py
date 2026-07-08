import time
from typing import Dict, Any

class TelemetryManager:
    def __init__(self):
        self.compile_times_ms: list = []
        self.lookup_latencies_us: list = []
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.transitions_evaluated: int = 0

    def record_compile(self, duration_ms: float) -> None:
        self.compile_times_ms.append(duration_ms)

    def record_lookup(self, duration_us: float) -> None:
        self.lookup_latencies_us.append(duration_us)

    def record_cache_hit(self) -> None:
        self.cache_hits += 1

    def record_cache_miss(self) -> None:
        self.cache_misses += 1

    def record_transition(self) -> None:
        self.transitions_evaluated += 1

    def get_prometheus_metrics(self) -> str:
        # Standard Prometheus plain text metrics output format
        lines = [
            "# HELP e8_compile_latency_ms Compiler compilation latency in milliseconds",
            "# TYPE e8_compile_latency_ms gauge",
            f"e8_compile_latency_ms {self.compile_times_ms[-1] if self.compile_times_ms else 0.0}",
            
            "# HELP e8_lookup_latency_us Transition lookup latency in microseconds",
            "# TYPE e8_lookup_latency_us gauge",
            f"e8_lookup_latency_us {sum(self.lookup_latencies_us)/len(self.lookup_latencies_us) if self.lookup_latencies_us else 0.0}",
            
            "# HELP e8_cache_hits_total Total count of compiler cache hits",
            "# TYPE e8_cache_hits_total counter",
            f"e8_cache_hits_total {self.cache_hits}",
            
            "# HELP e8_cache_misses_total Total count of compiler cache misses",
            "# TYPE e8_cache_misses_total counter",
            f"e8_cache_misses_total {self.cache_misses}",
            
            "# HELP e8_transitions_evaluated_total Total state transitions traversed",
            "# TYPE e8_transitions_evaluated_total counter",
            f"e8_transitions_evaluated_total {self.transitions_evaluated}"
        ]
        return "\n".join(lines)
