import os
import ast

def test_production_dependency_boundaries():
    # Root folders to check
    prod_dirs = ["e8_core", "e8_runtime", "e8_cli", "e8_backends"]
    workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    
    for dir_name in prod_dirs:
        dir_path = os.path.join(workspace_root, dir_name)
        if not os.path.exists(dir_path):
            continue
            
        for root, _, files in os.walk(dir_path):
            for file in files:
                if not file.endswith(".py"):
                    continue
                    
                file_path = os.path.join(root, file)
                with open(file_path, "r", encoding="utf-8") as f:
                    try:
                        tree = ast.parse(f.read(), filename=file_path)
                    except SyntaxError:
                        continue
                        
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for name in node.names:
                            assert not name.name.startswith("research"), f"Violated dependency rule: {file_path} imports {name.name} from research/"
                            assert not name.name.startswith("tests"), f"Violated dependency rule: {file_path} imports {name.name} from tests/"
                    elif isinstance(node, ast.ImportFrom):
                        if node.module:
                            assert not node.module.startswith("research"), f"Violated dependency rule: {file_path} imports {node.module} from research/"
                            assert not node.module.startswith("tests"), f"Violated dependency rule: {file_path} imports {node.module} from tests/"
