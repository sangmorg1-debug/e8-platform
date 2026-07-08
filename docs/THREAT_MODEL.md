# E8 Security Threat Model

This document outlines the security parameters, threat vectors, and mitigations designed for the E8 platform.

## Trusted Boundaries & Assets

*   **Asset**: Compiled `.e8c` bytecode packages.
*   **Asset**: Active token mask lookups in execution loops.
*   **Trust Boundary**: The boundaries between the compiler (compiling untrusted JSON schemas) and the runtime (executing FSMs).

## Threat Vectors & Mitigations

### 1. Malformed or Corrupted Artifacts

*   **Threat**: An attacker provides a truncated, modified, or malformed `.e8c` file to trigger memory exhaustion or buffer overflows in the execution engine.
*   **Mitigation**: The `ArtifactBuilder` checks the minimum header size (104 bytes as of `ARTIFACT_LAYOUT_VERSION = 2`) and verifies a SHA-256 checksum over the state/transition/mask/metadata payloads before parsing them. Verified empirically (`tests/test_e8_regressions.py`, `tests/test_e8_malformed_artifacts.py`, and ad hoc corruption testing during the Phase III audit): truncated headers, truncated payloads, a bad magic value, a single flipped payload byte, an out-of-range offset written into the header, and a well-formed-but-tampered layout-version field all raise a clean typed `ArtifactError`/`ValidationError` (see `e8_core/errors.py`) rather than crashing, hanging, or silently returning wrong data. Note the offset/length checks are checksum-driven, not an explicit per-field bounds check on the offset/length table -- an offset pointing past the end of the buffer produces a truncated slice that then fails the checksum, rather than raising a dedicated "offset out of range" error. Also verified: state IDs, equivalence class IDs, and token IDs outside the binary format's field widths (uint32/uint16) are now rejected at `IRValidator` time with a clean `ValidationError` naming the offending field -- previously this crashed with a raw, uncaught `struct.error` deep inside serialization.

### 2. Version Downgrade Attacks

*   **Threat**: An attacker passes an old `.e8c` bytecode package containing known bugs to force the runtime to use an insecure or unsupported FSM layout.
*   **Mitigation**: The runtime checks the binary `artifact_layout_version` header field for exact equality with the loader's supported `ARTIFACT_LAYOUT_VERSION` and rejects both older and newer layouts with a clear error directing the caller to `e8 migrate`. Note: `ir_version` itself is not currently checked against a minimum supported level -- only the physical artifact layout version is enforced.

### 3. Untrusted Plugin Execution

*   **Threat**: A malicious plugin is registered to execute unverified code during optimization passes.
*   **Mitigation**: Plugins must be verified and run through the `e8 certify` test harness checking capability API boundaries before registration.

## Out of Scope (What E8 Does NOT Defend Against)

*   **Compromised Compiler Hosts**: If the build environment or compiler python process itself is compromised, E8 cannot guarantee the integrity of output bytecode.
*   **Side-Channel Timing Attacks**: Token transition lookup times are not padded. Runtimes requiring defense against timing attacks must implement padding at the integration layer.
