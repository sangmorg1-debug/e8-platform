import os
from typing import Dict, Any
from e8_core.constraint_ir import ConstraintIR

class CppExporter:
    @staticmethod
    def export(ir: ConstraintIR, namespace: str = "e8_automata") -> str:
        # Generate C++ static const arrays
        lines = [
            "#pragma once",
            "#include <vector>",
            "#include <cstdint>",
            "",
            f"namespace {namespace} {{",
            "",
            "struct Transition {",
            "    uint32_t from_state;",
            "    uint16_t equivalence_class_id;",
            "    uint32_t to_state;",
            "};",
            "",
            "struct MaskDescriptor {",
            "    uint16_t equivalence_class_id;",
            "    std::vector<uint32_t> allowed_token_ids;",
            "};",
            "",
            f"const uint32_t STATE_COUNT = {len(ir.states)};",
            f"const uint32_t START_STATE = 0;",
            "",
            "const std::vector<Transition> TRANSITIONS = {"
        ]
        
        for t in ir.transitions:
            lines.append(f"    {{ {t.from_state}, {t.equivalence_class_id}, {t.to_state} }},")
            
        lines.append("};")
        lines.append("")
        lines.append("const std::vector<MaskDescriptor> MASKS = {")
        
        for m in ir.masks:
            tokens_str = ", ".join(str(tid) for tid in m.allowed_token_ids)
            lines.append(f"    {{ {m.equivalence_class_id}, {{ {tokens_str} }} }},")
            
        lines.append("};")
        lines.append("")
        
        accepting = ", ".join(str(s.id) for s in ir.states if s.is_accepting)
        lines.append(f"const std::vector<uint32_t> ACCEPTING_STATES = {{ {accepting} }};")
        lines.append(f"}} // namespace {namespace}")
        
        return "\n".join(lines)

class RustExporter:
    @staticmethod
    def export(ir: ConstraintIR, struct_name: str = "ConstraintFsm") -> str:
        # Generate Rust FSM code
        lines = [
            "#[derive(Debug, Clone)]",
            "pub struct Transition {",
            "    pub from_state: u32,",
            "    pub equivalence_class_id: u16,",
            "    pub to_state: u32,",
            "}",
            "",
            "#[derive(Debug, Clone)]",
            "pub struct MaskDescriptor {",
            "    pub equivalence_class_id: u16,",
            "    pub allowed_token_ids: &'static [u32],",
            "}",
            "",
            f"pub struct {struct_name};",
            "",
            f"impl {struct_name} {{",
            f"    pub const STATE_COUNT: u32 = {len(ir.states)};",
            "    pub const START_STATE: u32 = 0;",
            "",
            "    pub const TRANSITIONS: &'static [Transition] = &[",
        ]
        
        for t in ir.transitions:
            lines.append(f"        Transition {{ from_state: {t.from_state}, equivalence_class_id: {t.equivalence_class_id}, to_state: {t.to_state} }},")
            
        lines.append("    ];")
        lines.append("")
        
        # Build static token arrays
        for idx, m in enumerate(ir.masks):
            tokens_str = ", ".join(str(tid) for tid in m.allowed_token_ids)
            lines.append(f"    const MASK_TOKENS_{idx}: &'static [u32] = &[{tokens_str}];")
            
        lines.append("")
        lines.append("    pub const MASKS: &'static [MaskDescriptor] = &[")
        for idx, m in enumerate(ir.masks):
            lines.append(f"        MaskDescriptor {{ equivalence_class_id: {m.equivalence_class_id}, allowed_token_ids: Self::MASK_TOKENS_{idx} }},")
            
        lines.append("    ];")
        lines.append("")
        
        accepting = ", ".join(str(s.id) for s in ir.states if s.is_accepting)
        lines.append(f"    pub const ACCEPTING_STATES: &'static [u32] = &[{accepting}];")
        lines.append("}")
        
        return "\n".join(lines)

class TSExporter:
    @staticmethod
    def export(ir: ConstraintIR) -> str:
        # Generate TypeScript definitions and wrappers
        lines = [
            "export interface Transition {",
            "    fromState: number;",
            "    equivalenceClassId: number;",
            "    toState: number;",
            "}",
            "",
            "export interface MaskDescriptor {",
            "    equivalenceClassId: number;",
            "    allowedTokenIds: number[];",
            "}",
            "",
            f"export const STATE_COUNT = {len(ir.states)};",
            "export const START_STATE = 0;",
            "",
            "export const TRANSITIONS: Transition[] = ["
        ]
        
        for t in ir.transitions:
            lines.append(f"    {{ fromState: {t.from_state}, equivalenceClassId: {t.equivalence_class_id}, toState: {t.to_state} }},")
            
        lines.append("];")
        lines.append("")
        lines.append("export const MASKS: MaskDescriptor[] = [")
        
        for m in ir.masks:
            tokens_str = ", ".join(str(tid) for tid in m.allowed_token_ids)
            lines.append(f"    {{ equivalenceClassId: {m.equivalence_class_id}, allowedTokenIds: [{tokens_str}] }},")
            
        lines.append("];")
        lines.append("")
        
        accepting = ", ".join(str(s.id) for s in ir.states if s.is_accepting)
        lines.append(f"export const ACCEPTING_STATES = [{accepting}];")
        
        return "\n".join(lines)
