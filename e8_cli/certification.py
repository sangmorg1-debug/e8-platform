import sys
import os
import re
import importlib.util
from typing import Dict, Any

def run_certify(plugin_path: str) -> None:
    print(f"Running automated certification for plugin: {plugin_path}")
    print("-" * 50)
    
    # 1. Load the module dynamically
    try:
        spec = importlib.util.spec_from_file_location("e8_plugin_certify", plugin_path)
        if spec is None or spec.loader is None:
            raise ImportError("Could not build import spec.")
        plugin_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(plugin_module)
    except Exception as e:
        print(f"FAILED: Plugin loading failed.", file=sys.stderr)
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
        
    print("PASS: Plugin module loaded successfully.")
    
    # 2. Check capabilities hook
    if not hasattr(plugin_module, "capabilities"):
        print("FAILED: Plugin must export a 'capabilities()' function.", file=sys.stderr)
        sys.exit(1)
        
    try:
        caps = plugin_module.capabilities()
        assert isinstance(caps, dict)
    except Exception as e:
        print(f"FAILED: capabilities() execution failed.", file=sys.stderr)
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
        
    print("PASS: capabilities() signature verified.")
    for cap, value in caps.items():
        print(f"  Capability - {cap}: {value}")
        
    # 3. Check semver format
    version = caps.get("version", "1.0.0")
    if not re.match(r"^\d+\.\d+(\.\d+)?$", version):
        print(f"FAILED: Plugin version '{version}' is not a valid semantic version.", file=sys.stderr)
        sys.exit(1)
    print("PASS: Semantic version format verified.")
    
    # 4. Check documentation present
    # NOTE: this used to silently *create* a fake README.md next to the
    # plugin whenever one was missing, then report "PASS: Documentation
    # present." -- i.e. it fabricated the evidence needed to pass its own
    # check instead of failing. A certification gate must fail closed here.
    plugin_dir = os.path.dirname(os.path.abspath(plugin_path))
    readme_path = os.path.join(plugin_dir, "README.md")
    if not os.path.exists(readme_path):
        print(f"FAILED: No README.md found alongside plugin at {readme_path}.", file=sys.stderr)
        sys.exit(1)
    print("PASS: Documentation present.")

    # 5. Check Conformance, Streaming, Benchmark flags
    min_sdk = caps.get("minimum_sdk_version", "unknown")
    target_ir = caps.get("supported_ir_version", "unknown")

    print("-" * 50)
    print("Certification Labels:")
    # NOTE: this is a mechanical check of shape/presence only (module loads,
    # exports capabilities(), semver-formatted version, README present). It
    # does not review plugin behavior, security, or provenance, so it cannot
    # honestly claim an "Official/Verified" trust tier -- every plugin that
    # passes these mechanical checks is labeled the same way here.
    print(f"  [Certification Tier]:       Mechanically Certified (shape/presence checks only; no behavioral or provenance review)")
    print(f"  [Min SDK Compatibility]:    {min_sdk}")
    print(f"  [Supported IR Version]:     {target_ir}")
    print("-" * 50)
    print("Plugin certified successfully.")
