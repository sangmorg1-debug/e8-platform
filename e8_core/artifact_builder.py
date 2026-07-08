import struct
import hashlib
import json
from typing import Dict, Any, Tuple
from e8_core.constraint_ir import ConstraintIR, Transition, MaskDescriptor, State
from e8_core.errors import ArtifactError
from e8_core.pass_manager import IRValidator

# Binary layout format version. Bumped 1 -> 2 because a genuine state table
# section was added: previously states were reconstructed purely from
# transition endpoints, which silently dropped any isolated/zero-transition
# state (e.g. a single-state "accepts immediately" automaton) on save/load.
ARTIFACT_LAYOUT_VERSION = 2

class ArtifactBuilder:
    @staticmethod
    def build_binary(ir: ConstraintIR, metadata: Dict[str, Any]) -> Tuple[bytes, Dict[str, Any]]:
        # Defensive validation: callers that construct/mutate a ConstraintIR
        # and call build_binary() directly (bypassing Compiler/PassManager)
        # used to be able to feed struct.pack() out-of-range integers,
        # crashing with a raw `struct.error` deep inside serialization
        # instead of a clean, typed ValidationError naming the field.
        IRValidator.validate(ir)

        # 1. Serialize State Table
        # Format: num_states (4B) + [state_id (4B) + is_accepting (1B)] * num_states
        states_payload = struct.pack("<I", len(ir.states))
        for s in ir.states:
            states_payload += struct.pack("<I?", s.id, s.is_accepting)

        # 2. Serialize Transition Table
        # Format: num_transitions (4B) + [from_state (4B) + equivalence_class_id (2B) + to_state (4B)] * num_transitions
        transitions_payload = struct.pack("<I", len(ir.transitions))
        for t in ir.transitions:
            transitions_payload += struct.pack("<IHI", t.from_state, t.equivalence_class_id, t.to_state)

        # 3. Serialize Mask Table
        # Format: num_masks (4B) + [equivalence_class_id (2B) + num_tokens (4B) + token_ids (4B * num_tokens)] * num_masks
        masks_payload = struct.pack("<I", len(ir.masks))
        for m in ir.masks:
            masks_payload += struct.pack("<HI", m.equivalence_class_id, len(m.allowed_token_ids))
            for tok_id in m.allowed_token_ids:
                masks_payload += struct.pack("<I", tok_id)

        # 4. Create Metadata JSON
        # IMPORTANT: serialize an enriched copy, not the raw caller-supplied
        # `metadata` dict. Previously this embedded only what the caller
        # happened to pass in, so fields this method itself computes
        # (artifact_version's default, artifact_layout_version) were absent
        # after a save/load round trip unless the caller pre-populated them
        # -- true for e8_core.migration (which does set artifact_version
        # before calling this) but not for a fresh Compiler.compile() (which
        # doesn't), so E8C-014 ("metadata SHALL contain the compiler and
        # artifact versions") silently failed for ordinary compiled artifacts.
        metadata_for_payload = dict(metadata)
        metadata_for_payload.setdefault("artifact_version", 1)
        metadata_for_payload["artifact_layout_version"] = ARTIFACT_LAYOUT_VERSION
        meta_payload = json.dumps(metadata_for_payload, indent=2).encode("utf-8")

        # Calculate Offsets and Lengths
        # Header size: Magic (4B) + IR_Version (2B) + Artifact_Layout_Version (2B)
        #   + 8 offsets/lengths (64B) + Checksum (32B) = 104 bytes
        header_size = 104

        state_offset = header_size
        state_len = len(states_payload)

        transition_offset = state_offset + state_len
        transition_len = len(transitions_payload)

        mask_offset = transition_offset + transition_len
        mask_len = len(masks_payload)

        meta_offset = mask_offset + mask_len
        meta_len = len(meta_payload)

        # Calculate payload checksum (SHA-256 over all four payloads combined)
        hasher = hashlib.sha256()
        hasher.update(states_payload)
        hasher.update(transitions_payload)
        hasher.update(masks_payload)
        hasher.update(meta_payload)
        checksum_bytes = hasher.digest()
        checksum_hex = checksum_bytes.hex()

        # Pack Header
        # Magic: b'E8C\x00'
        # ir_version: unsigned short
        # artifact_layout_version: unsigned short (binary layout format, see ARTIFACT_LAYOUT_VERSION)
        # Offsets and lengths packed as unsigned long long (<Q)
        header = b'E8C\x00'
        header += struct.pack("<HH", ir.version, ARTIFACT_LAYOUT_VERSION)
        header += struct.pack(
            "<QQQQQQQQ",
            state_offset, state_len,
            transition_offset, transition_len,
            mask_offset, mask_len,
            meta_offset, meta_len
        )
        header += checksum_bytes

        # Final bytecode payload
        bytecode = header + states_payload + transitions_payload + masks_payload + meta_payload

        # Update manifest details returning manifest dictionary conforming to schema
        manifest = {
            "magic": "E8C\x00",
            # Content/schema version tracked by e8_core.migration (independent of the
            # physical binary layout below); fresh, never-migrated compiles start at 1.
            "artifact_version": metadata_for_payload["artifact_version"],
            "artifact_layout_version": ARTIFACT_LAYOUT_VERSION,
            "ir_version": ir.version,
            "compiler_version": metadata.get("compiler_version", "0.1.0"),
            "optimizer_profile": metadata.get("optimizer_profile", "balanced"),
            "optimization_passes": metadata.get("optimization_passes", []),
            "source_grammar_type": metadata.get("source_grammar_type", "json"),
            "capabilities": metadata.get("capabilities", {
                "generation": "full",
                "verification": "full",
                "streaming": "full",
                "batching": "partial"
            }),
            "layout": {
                "state_table_offset": state_offset,
                "state_table_length": state_len,
                "transition_table_offset": transition_offset,
                "transition_table_length": transition_len,
                "mask_table_offset": mask_offset,
                "mask_table_length": mask_len
            },
            "checksum": checksum_hex,
            "build_fingerprint": metadata.get("build_fingerprint", "default"),
            "determinism": metadata.get("determinism", {
                "bytecode_stable": True,
                "execution_deterministic": True
            })
        }

        return bytecode, manifest

    @staticmethod
    def load_binary(bytecode: bytes) -> Tuple[ConstraintIR, Dict[str, Any]]:
        if len(bytecode) < 104:
            raise ArtifactError("Invalid artifact: Bytecode length is smaller than header size.")

        # Verify Magic
        magic = bytecode[0:4]
        if magic != b'E8C\x00':
            raise ArtifactError(f"Invalid magic bytes: Expected E8C\\x00, found {magic}")

        # Extract IR version and artifact layout version
        ir_version, artifact_layout_version = struct.unpack("<HH", bytecode[4:8])

        if artifact_layout_version != ARTIFACT_LAYOUT_VERSION:
            raise ArtifactError(
                f"Unsupported artifact layout version: {artifact_layout_version} "
                f"(this loader supports layout version {ARTIFACT_LAYOUT_VERSION}). "
                f"Use `e8 migrate` to upgrade older artifacts."
            )

        # Extract Offsets & Lengths
        offsets = struct.unpack("<QQQQQQQQ", bytecode[8:72])
        (state_offset, state_len,
         transition_offset, transition_len,
         mask_offset, mask_len,
         meta_offset, meta_len) = offsets

        # Extract Checksum
        expected_checksum_bytes = bytecode[72:104]

        # Extract Payloads
        states_payload = bytecode[state_offset:state_offset + state_len]
        transitions_payload = bytecode[transition_offset:transition_offset + transition_len]
        masks_payload = bytecode[mask_offset:mask_offset + mask_len]
        meta_payload = bytecode[meta_offset:meta_offset + meta_len]

        # Verify SHA-256 Checksum
        hasher = hashlib.sha256()
        hasher.update(states_payload)
        hasher.update(transitions_payload)
        hasher.update(masks_payload)
        hasher.update(meta_payload)
        actual_checksum_bytes = hasher.digest()

        if actual_checksum_bytes != expected_checksum_bytes:
            raise ArtifactError("Checksum verification failed: Corrupt .e8c payload bytes.")

        # Parse States
        num_states = struct.unpack("<I", states_payload[0:4])[0]
        states = []
        idx = 4
        for _ in range(num_states):
            state_id, is_accepting = struct.unpack("<I?", states_payload[idx:idx + 5])
            states.append(State(id=state_id, is_accepting=is_accepting))
            idx += 5

        # Parse Transitions
        num_transitions = struct.unpack("<I", transitions_payload[0:4])[0]
        transitions = []
        idx = 4
        for _ in range(num_transitions):
            from_state, eq_class, to_state = struct.unpack("<IHI", transitions_payload[idx:idx + 10])
            transitions.append(Transition(from_state=from_state, equivalence_class_id=eq_class, to_state=to_state))
            idx += 10

        # Parse Masks
        num_masks = struct.unpack("<I", masks_payload[0:4])[0]
        masks = []
        idx = 4
        for _ in range(num_masks):
            eq_class, num_tokens = struct.unpack("<HI", masks_payload[idx:idx + 6])
            idx += 6
            token_ids = []
            for _ in range(num_tokens):
                token_ids.append(struct.unpack("<I", masks_payload[idx:idx + 4])[0])
                idx += 4
            masks.append(MaskDescriptor(equivalence_class_id=eq_class, allowed_token_ids=token_ids))

        # Parse Metadata JSON
        meta_dict = json.loads(meta_payload.decode("utf-8"))
        # The header is authoritative for the physical layout version (it's
        # what gated loading this file at all, above); make sure it's
        # reflected in the returned dict even for older payloads that predate
        # this field, rather than relying solely on what got embedded in JSON.
        meta_dict["artifact_layout_version"] = artifact_layout_version
        meta_dict.setdefault("artifact_version", 1)

        # Construct ConstraintIR object directly from the serialized state table
        # (not reconstructed from transitions/metadata -- see ARTIFACT_LAYOUT_VERSION).
        ir = ConstraintIR(
            version=ir_version,
            metadata=meta_dict.get("metadata", {}),
            states=states,
            transitions=transitions,
            masks=masks,
            annotations=meta_dict.get("annotations", {})
        )

        return ir, meta_dict
