import pytest
import os
from e8_frontends import RegexFrontend, JSONSchemaFrontend
from e8_runtime.backend import VerificationBackend

def test_regex_frontend_compilation():
    frontend = RegexFrontend()
    # Matches a sequence of 'a' followed by one or more 'b's: ab+
    ir = frontend.parse("ab+")
    
    verifier = VerificationBackend()
    verifier.load(ir)
    
    # Verify accepted sequences
    assert verifier.verify_sequence([ord('a'), ord('b')]) is True
    assert verifier.verify_sequence([ord('a'), ord('b'), ord('b')]) is True
    
    # Verify rejected sequences
    assert verifier.verify_sequence([ord('a')]) is False
    assert verifier.verify_sequence([ord('b')]) is False
    assert verifier.verify_sequence([ord('a'), ord('b'), ord('c')]) is False

def test_json_schema_frontend_compilation():
    frontend = JSONSchemaFrontend()
    
    # 1. Test boolean schema
    ir_bool = frontend.parse('{"type": "boolean"}')
    verifier_bool = VerificationBackend()
    verifier_bool.load(ir_bool)
    
    assert verifier_bool.verify_sequence([ord(c) for c in "true"]) is True
    assert verifier_bool.verify_sequence([ord(c) for c in "false"]) is True
    assert verifier_bool.verify_sequence([ord(c) for c in "maybe"]) is False

    # 2. Test object schema with nested boolean property
    ir_obj = frontend.parse('{"type": "object", "properties": {"status": {"type": "boolean"}}}')
    verifier_obj = VerificationBackend()
    verifier_obj.load(ir_obj)
    
    assert verifier_obj.verify_sequence([ord(c) for c in '{"status":true}']) is True
    assert verifier_obj.verify_sequence([ord(c) for c in '{"status":false}']) is True
    assert verifier_obj.verify_sequence([ord(c) for c in '{"status":maybe}']) is False
