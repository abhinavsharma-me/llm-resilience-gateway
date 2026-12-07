"""Model-Family Prompt Adapter Registry (XML for Claude, Markdown for GPT, Context-First for Gemini) (Day 36)."""
from __future__ import annotations

from llm_gateway.domain.ast import CanonicalMessage, SemanticPrompt


class PromptAdapterRegistry:
    """Renders structured SemanticPrompts into each model family's optimal post-training format."""

    @staticmethod
    def render_messages(prompt: SemanticPrompt, family: str) -> list[CanonicalMessage]:
        joined_docs = "\n\n".join(prompt.context_docs)
        few_shot_block = ""
        if prompt.few_shot_examples:
            pairs = [
                f"Input: {inp}\nOutput: {out}" for inp, out in prompt.few_shot_examples
            ]
            few_shot_block = "\n\n".join(pairs)

        if family == "anthropic":
            parts = []
            if joined_docs:
                parts.append(f"<documents>\n{joined_docs}\n</documents>")
            if few_shot_block:
                parts.append(f"<examples>\n{few_shot_block}\n</examples>")
            parts.append(f"<query>{prompt.query}</query>")
            return [
                CanonicalMessage.text("system", f"<instructions>\n{prompt.instructions}\n</instructions>"),
                CanonicalMessage.text("user", "\n\n".join(parts)),
            ]

        if family == "openai":
            parts = []
            if joined_docs:
                parts.append(f"## Reference Documents\n{joined_docs}")
            if few_shot_block:
                parts.append(f"## Examples\n{few_shot_block}")
            parts.append(f"## Task\n{prompt.query}")
            return [
                CanonicalMessage.text("system", f"## Instructions\n{prompt.instructions}"),
                CanonicalMessage.text("user", "\n\n".join(parts)),
            ]

        # Gemini / open-weight default: static long context first, crisp instructions & query at end
        parts = []
        if joined_docs:
            parts.append(f"Reference Documents:\n{joined_docs}")
        if few_shot_block:
            parts.append(f"Examples:\n{few_shot_block}")
        parts.append(f"Question:\n{prompt.query}")
        return [
            CanonicalMessage.text("system", prompt.instructions),
            CanonicalMessage.text("user", "\n\n".join(parts)),
        ]
