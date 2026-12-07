#!/usr/bin/env python3
"""Strict Repository & Script Validator (CI/CD Gate).

Enforces:
  1. Valid Python AST syntax across src/, tests/, scripts/, and examples/.
  2. Strict Python standards in src/llm_gateway/:
     - Return type annotations on all functions/methods.
     - No bare `except:`, `eval(`, `exec(`, `breakpoint()`, or hardcoded secret tokens.
     - Module docstrings on all src/llm_gateway/*.py files.
  3. Strict shell script safety: `set -euo pipefail` + `bash -n` syntax validation.
  4. Declarative YAML configuration validation against GatewayConfig schema.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src" / "llm_gateway"

SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
)


def _iter_py_files() -> list[Path]:
    files: list[Path] = []
    for folder in ("src", "tests", "scripts", "examples"):
        base = ROOT / folder
        if base.exists():
            files.extend(sorted(base.rglob("*.py")))
    return files


def validate_python_files() -> list[str]:
    """Check Python AST syntax, type annotations, docstrings, and banned patterns."""
    errors: list[str] = []

    for py_file in _iter_py_files():
        rel = py_file.relative_to(ROOT).as_posix()
        source = py_file.read_text(encoding="utf-8")

        for pat in SECRET_PATTERNS:
            if pat.search(source):
                errors.append(f"[Security] Possible hardcoded secret pattern in {rel}")

        try:
            tree = ast.parse(source, filename=str(py_file))
        except SyntaxError as exc:
            errors.append(f"[Syntax] {rel}:{exc.lineno}: {exc.msg}")
            continue

        is_src_module = py_file.is_relative_to(SRC_DIR) and py_file.name != "__init__.py"
        if is_src_module and ast.get_docstring(tree) is None:
            errors.append(f"[Docstring] Missing module docstring in {rel}")

        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                errors.append(f"[Safety] Bare 'except:' forbidden in {rel}:{node.lineno}")

            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in {"eval", "exec", "breakpoint"}:
                    errors.append(f"[Safety] Forbidden call '{node.func.id}()' in {rel}:{node.lineno}")

            if is_src_module and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.returns is None:
                    errors.append(
                        f"[Typing] Missing return annotation on '{node.name}' in {rel}:{node.lineno}"
                    )

    return errors


def validate_shell_scripts() -> list[str]:
    """Check all .sh scripts for strict mode (`set -euo pipefail`) and bash syntax."""
    errors: list[str] = []
    for sh_file in sorted(ROOT.rglob("*.sh")):
        rel = sh_file.relative_to(ROOT).as_posix()
        content = sh_file.read_text(encoding="utf-8")
        if "set -euo pipefail" not in content:
            errors.append(f"[Shell] {rel} must enforce 'set -euo pipefail'")
        proc = subprocess.run(["bash", "-n", str(sh_file)], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            errors.append(f"[Shell Syntax] {rel}: {proc.stderr.strip()}")
    return errors


def validate_configs_and_workflows() -> list[str]:
    """Validate declarative gateway YAML configs and GitHub workflow YAML."""
    errors: list[str] = []
    sys.path.insert(0, str(ROOT / "src"))

    try:
        from llm_gateway.config.schema import load_config_from_yaml
    except Exception as exc:
        return [f"[Config] Failed to import GatewayConfig: {exc}"]

    for yaml_file in sorted((ROOT / "config").glob("*.yaml")):
        rel = yaml_file.relative_to(ROOT).as_posix()
        try:
            cfg = load_config_from_yaml(yaml_file)
            if not cfg.tiers:
                errors.append(f"[Config] {rel} defines zero tiers")
        except Exception as exc:
            errors.append(f"[Config] {rel} failed GatewayConfig validation: {exc}")

    ci_yml = ROOT / ".github" / "workflows" / "ci.yml"
    if ci_yml.exists():
        try:
            import yaml  # type: ignore

            parsed = yaml.safe_load(ci_yml.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict) or "jobs" not in parsed:
                errors.append("[CI] .github/workflows/ci.yml is missing 'jobs'")
        except ImportError:
            pass
        except Exception as exc:
            errors.append(f"[CI] .github/workflows/ci.yml invalid YAML: {exc}")

    return errors


def main() -> int:
    errors = validate_python_files() + validate_shell_scripts() + validate_configs_and_workflows()
    if errors:
        print("Strict repository validation FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print("Strict repository validation PASSED (Python AST/typing/safety + Shell + YAML configs).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
