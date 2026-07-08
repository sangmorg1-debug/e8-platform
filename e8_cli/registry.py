import sys

# NOTE: This is a local, offline mock/demo registry. It performs no network
# requests, downloads no files, verifies no signatures, and does not persist
# anything to a cache directory -- it exists to demonstrate the intended CLI
# UX ahead of a real registry service. Earlier output claimed a "SHA-256
# payload integrity check passed", which was false (no such check ran); that
# line has been removed rather than left as an unverified security claim.
_KNOWN_CONSTRAINTS = {
    "json_boolean": ("json", "v1.0", "Standard JSON Boolean validator"),
    "invoice": ("json", "v1.2", "Enterprise Invoice JSON schema"),
    "email_address": ("regex", "v1.0", "Robust RFC 5322 email regex FSM"),
}
_KNOWN_PLUGINS = {
    "e8_vllm_plugin": ("v1.4", "vLLM serving framework backend plugin"),
    "e8_sglang_plugin": ("v1.2", "SGLang framework integration plugin"),
}


def run_registry_search(query: str) -> None:
    print(f"Searching E8 registries for: '{query}' (mock/offline registry -- no network access)")
    print("-" * 50)
    print("Constraint Registry Results:")
    for name, (kind, version, desc) in _KNOWN_CONSTRAINTS.items():
        print(f"  [{kind}] {name} ({version}) - {desc}")
    print("-" * 50)
    print("Plugin Registry Results:")
    for name, (version, desc) in _KNOWN_PLUGINS.items():
        print(f"  [integration] {name} ({version}) - {desc}")
    print("-" * 50)

def run_registry_install(name: str) -> None:
    print(f"Installing package from E8 registry: '{name}' (mock/offline registry -- nothing is downloaded)")
    print("-" * 50)
    if name in _KNOWN_CONSTRAINTS:
        print(f"Successfully installed constraint '{name}' (mock registry entry; no file was actually downloaded).")
    elif name in _KNOWN_PLUGINS:
        print(f"Successfully registered plugin '{name}' (mock registry entry; no plugin was actually installed).")
    else:
        print(f"Error: Package '{name}' not found in registries.", file=sys.stderr)
        sys.exit(1)
    print("-" * 50)
