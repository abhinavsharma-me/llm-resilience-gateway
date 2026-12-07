#!/usr/bin/env python3
"""Strict Hexagonal Boundary & Architecture Diagram Enforcer.

Fails with a non-zero exit code if:
  1. Any module violates Hexagonal Architecture import boundaries.
  2. Required Mermaid architecture diagrams are missing, malformed, or contain
     unsupported syntax / unquoted special characters in node labels.
  3. Diagrammed architectural symbols or states drift from actual code in src/.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_PKG = ROOT / "src" / "llm_gateway"

VENDOR_SDKS = {
    "openai",
    "anthropic",
    "boto3",
    "botocore",
    "google",
    "httpx",
    "fastapi",
    "starlette",
    "uvicorn",
    "redis",
    "opentelemetry",
}

SUPPORTED_MERMAID_HEADERS = (
    "flowchart ",
    "graph ",
    "sequenceDiagram",
    "stateDiagram-v2",
    "stateDiagram",
    "classDiagram",
    "erDiagram",
    "xychart-beta",
)

REQUIRED_DIAGRAM_SYMBOLS = (
    "LLMResilienceGateway",
    "CanonicalRequest",
    "CanonicalResponse",
    "LLMProviderAdapter",
    "StateStorePort",
    "OpenAIAdapter",
    "AnthropicAdapter",
    "BedrockAdapter",
    "GeminiAdapter",
    "OpenRouterAdapter",
    "MockProviderAdapter",
    "InMemoryStateStore",
    "ResilientRedisStateStore",
    "RateLimiterStore",
    "SingleflightCoalescer",
    "CompliancePolicyFilter",
    "CircuitBreakerStore",
    "MultiObjectiveScorer",
    "PromptAdapterRegistry",
    "SchemaCompiler",
    "BulkheadPool",
    "HedgedExecutor",
    "ProviderErrorNormalizer",
    "SilentDegradationGuard",
    "GracefulDegradationHandler",
    "GatewayTelemetry",
    "CLOSED",
    "OPEN",
    "HALF_OPEN",
    "RAMPING",
)


def _extract_imports(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.level > 0:
                # Relative import within package
                rel_pkg = py_file.relative_to(SRC_PKG.parent).parent
                parts = list(rel_pkg.parts[: len(rel_pkg.parts) - (node.level - 1)])
                imports.append(".".join([*parts, node.module]))
            else:
                imports.append(node.module)
    return imports


def check_hexagonal_boundaries() -> list[str]:
    """Verify strict dependency direction across Hexagonal layers."""
    errors: list[str] = []

    for py_file in sorted(SRC_PKG.rglob("*.py")):
        rel = py_file.relative_to(SRC_PKG).as_posix()
        imports = _extract_imports(py_file)

        if rel.startswith("domain/"):
            forbidden_internal = (
                "llm_gateway.adapters",
                "llm_gateway.server",
                "llm_gateway.store",
                "llm_gateway.resilience",
                "llm_gateway.routing",
                "llm_gateway.quality",
                "llm_gateway.observability",
                "llm_gateway.ports",
                "llm_gateway.gateway",
                "llm_gateway.config",
            )
            for mod in imports:
                top = mod.split(".")[0]
                if top in VENDOR_SDKS:
                    errors.append(f"[Hexagonal Violation] {rel} imports vendor/infra SDK '{mod}'")
                if mod.startswith(forbidden_internal):
                    errors.append(f"[Hexagonal Violation] domain module {rel} imports '{mod}'")

        elif rel.startswith("ports/"):
            allowed_internal = ("llm_gateway.ports", "llm_gateway.domain", "llm_gateway.config")
            for mod in imports:
                top = mod.split(".")[0]
                if top in VENDOR_SDKS:
                    errors.append(f"[Hexagonal Violation] ports module {rel} imports '{mod}'")
                if mod.startswith("llm_gateway.") and not mod.startswith(allowed_internal):
                    errors.append(f"[Hexagonal Violation] ports module {rel} imports '{mod}'")

        elif rel.startswith(("resilience/", "routing/", "quality/")) or rel == "gateway.py":
            for mod in imports:
                top = mod.split(".")[0]
                if top in {"openai", "anthropic", "boto3", "botocore", "google", "fastapi", "uvicorn"}:
                    errors.append(f"[Hexagonal Violation] core module {rel} imports SDK/framework '{mod}'")
                if mod.startswith(("llm_gateway.adapters", "llm_gateway.server")):
                    errors.append(f"[Hexagonal Violation] core module {rel} imports outer layer '{mod}'")

    return errors


def _extract_mermaid_blocks(md_path: Path) -> list[str]:
    text = md_path.read_text(encoding="utf-8")
    pattern = re.compile(r"```mermaid\s*\n(.*?)```", re.DOTALL)
    return [m.strip() for m in pattern.findall(text)]


def _collect_defined_symbols() -> set[str]:
    symbols: set[str] = set()
    for py_file in SRC_PKG.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                symbols.add(node.name)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        symbols.add(target.id)
    return symbols


def check_architecture_diagrams() -> list[str]:
    """Verify Mermaid diagrams exist, pass syntax checks, and match codebase symbols."""
    errors: list[str] = []
    adr_path = ROOT / "ARCHITECTURE_DECISIONS.md"
    readme_path = ROOT / "README.md"

    if not adr_path.exists():
        return ["Missing ARCHITECTURE_DECISIONS.md"]
    if not readme_path.exists():
        return ["Missing README.md"]

    adr_blocks = _extract_mermaid_blocks(adr_path)
    readme_blocks = _extract_mermaid_blocks(readme_path)

    if len(adr_blocks) < 3:
        errors.append(
            f"ARCHITECTURE_DECISIONS.md must contain at least 3 Mermaid diagrams (found {len(adr_blocks)})"
        )
    if len(readme_blocks) < 1:
        errors.append("README.md must contain at least 1 Mermaid architecture diagram")

    all_blocks = [("ARCHITECTURE_DECISIONS.md", i + 1, b) for i, b in enumerate(adr_blocks)] + [
        ("README.md", i + 1, b) for i, b in enumerate(readme_blocks)
    ]

    has_state_diagram = False
    for fname, idx, block in all_blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            errors.append(f"{fname} diagram #{idx} is empty")
            continue
        header = lines[0]
        if not header.startswith(SUPPORTED_MERMAID_HEADERS):
            errors.append(f"{fname} diagram #{idx} has unsupported header '{header}'")
        if header.startswith("stateDiagram"):
            has_state_diagram = True

        # Check for HTML tags inside mermaid blocks
        if re.search(r"<[a-zA-Z/][^>]*>", block):
            errors.append(f"{fname} diagram #{idx} contains HTML tags (forbidden for portability)")

        # Check for unquoted node labels containing parentheses inside [...]
        for match in re.finditer(r"\[([^\]\"]+)\]", block):
            label = match.group(1)
            if "(" in label or ")" in label:
                errors.append(f"{fname} diagram #{idx} has unquoted parentheses in node label '[{label}]'")

    if not has_state_diagram:
        errors.append("Missing required Circuit Breaker stateDiagram-v2 in architecture docs")

    combined_adr_diagrams = "\n".join(adr_blocks)
    defined_symbols = _collect_defined_symbols()

    for sym in REQUIRED_DIAGRAM_SYMBOLS:
        if sym not in combined_adr_diagrams:
            errors.append(
                f"Architecture diagram drift: '{sym}' is missing from ARCHITECTURE_DECISIONS.md diagrams"
            )
        if sym not in defined_symbols:
            errors.append(
                f"Architecture diagram drift: '{sym}' is in diagrams but not defined in src/llm_gateway/"
            )

    return errors


def main() -> int:
    errors = check_hexagonal_boundaries() + check_architecture_diagrams()
    if errors:
        print("Architecture validation FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print("Architecture validation PASSED (Hexagonal boundaries + Mermaid diagrams + anti-drift).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
