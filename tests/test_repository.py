from pathlib import Path
import ast
import hashlib
import json
import re
import tokenize

ROOT = Path(__file__).resolve().parents[1]



class StripDocumentation(ast.NodeTransformer):
    def visit(self, node):
        node = super().visit(node)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (node.body and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)):
                node.body = node.body[1:]
        return node



def executable_digest(path):
    tree = StripDocumentation().visit(ast.parse(path.read_text()))
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()



def test_scientific_code_matches_pre_cleanup_syntax():
    data = json.loads((ROOT / "audit/source_equivalence.json").read_text())
    files = data["python_files"]
    for name, record in files.items():
        assert executable_digest(ROOT / name) == record["reference_executable_sha256"], name



def test_approved_scientific_artifacts_are_unchanged():
    records = json.loads((ROOT / "audit/reference_artifacts.json").read_text())["sha256"]
    for name, expected in records.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name



def test_repository_branding_and_workflow():
    readme = (ROOT / "README.md").read_text()
    assert readme.startswith("# Deep Hedging\n")
    assert "Dianhong Fu (df2919)" in readme
    assert "--mode full" in readme and "--mode evaluate" in readme
    workflow = (ROOT / ".github/workflows/tests.yml").read_text()
    assert "python -m pytest -q" in workflow
    assert "contents: read" in workflow
    assert "pull_request:" in workflow



def test_readme_local_links_exist():
    readme = (ROOT / "README.md").read_text()
    for link in re.findall(r"\]\(([^)]+)\)", readme):
        if "://" not in link and not link.startswith("#"):
            assert (ROOT / link.split("#", 1)[0]).exists(), link



def test_ignore_rules_keep_reference_data_trackable():
    rules = (ROOT / ".gitignore").read_text().splitlines()
    for path in [".venv/", "__pycache__/", ".env", "reproduction/", "build/", "dist/"]:
        assert path in rules
    for path in ["results/", "checkpoints/", "*.pt", "*.npz"]:
        assert path not in rules



def test_no_todo_or_placeholder_code_comments():
    for folder in ["hedger", "scripts"]:
        for path in (ROOT / folder).glob("*.py"):
            with tokenize.open(path) as stream:
                comments = [token.string for token in tokenize.generate_tokens(stream.readline)
                            if token.type == tokenize.COMMENT]
            for comment in comments:
                assert not re.search(r"\b(TODO|FIXME|placeholder)\b", comment, re.I), path.name
