"""Canonical Pydantic v2 Schema Transpiler for OpenAI, Anthropic, and Gemini (Day 19 & 37)."""

from __future__ import annotations

import copy
import json
from typing import Any

from pydantic import BaseModel, ValidationError


class SchemaCompiler:
    """Compiles a single Canonical Pydantic model into each provider's native schema dialect."""

    @classmethod
    def compile(cls, model_cls: type[BaseModel], family: str) -> dict[str, Any]:
        base = copy.deepcopy(model_cls.model_json_schema())
        if family == "openai":
            cls._harden_openai_strict(base)
            return {
                "type": "json_schema",
                "json_schema": {
                    "name": model_cls.__name__,
                    "strict": True,
                    "schema": base,
                },
            }
        if family == "anthropic":
            return {
                "tool": {
                    "name": f"emit_{model_cls.__name__.lower()}",
                    "description": f"Emit structured {model_cls.__name__} JSON output.",
                    "input_schema": base,
                },
                "tool_choice": {"type": "tool", "name": f"emit_{model_cls.__name__.lower()}"},
            }
        if family == "gemini":
            cls._strip_unsupported_gemini_keys(base)
            return {"response_mime_type": "application/json", "response_schema": base}
        return {"json_schema": base}

    @classmethod
    def validate_and_parse(cls, model_cls: type[BaseModel], raw_text: str) -> BaseModel:
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if len(lines) >= 2:
                cleaned = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:])
        data = json.loads(cleaned)
        return model_cls.model_validate(data)

    @classmethod
    def build_repair_instruction(cls, raw_text: str, exc: Exception) -> str:
        err_detail = exc.json() if isinstance(exc, ValidationError) else str(exc)
        return (
            "Your previous output failed strict JSON schema validation.\n"
            f"Validation error: {err_detail}\n"
            f"Previous invalid output: {raw_text[:600]}\n"
            "Return ONLY a valid JSON object strictly matching the required schema."
        )

    @classmethod
    def _harden_openai_strict(cls, node: dict[str, Any]) -> None:
        if node.get("type") == "object":
            node["additionalProperties"] = False
            if "properties" in node:
                node["required"] = list(node["properties"].keys())
                for v in node["properties"].values():
                    if isinstance(v, dict):
                        cls._harden_openai_strict(v)
        if "items" in node and isinstance(node["items"], dict):
            cls._harden_openai_strict(node["items"])
        for def_node in node.get("$defs", {}).values():
            if isinstance(def_node, dict):
                cls._harden_openai_strict(def_node)

    @classmethod
    def _strip_unsupported_gemini_keys(cls, node: dict[str, Any]) -> None:
        node.pop("additionalProperties", None)
        node.pop("title", None)
        if "properties" in node:
            for v in node["properties"].values():
                if isinstance(v, dict):
                    cls._strip_unsupported_gemini_keys(v)
        if "items" in node and isinstance(node["items"], dict):
            cls._strip_unsupported_gemini_keys(node["items"])
