"""Loading of the versioned prompt templates from configs/prompts.yaml (Phase 14-15).

This module owns nothing about rendering (that's builder.py) -- only typed access to
the instruction texts, serialization-variant identifiers, and missing-field-style
identifiers defined in configuration.
"""

from __future__ import annotations

from dataclasses import dataclass

from jth_mr.utils.config import load_config


@dataclass(frozen=True)
class PromptTemplates:
    template_version: str
    instruction_a_text: str
    instruction_b_text: str
    schema_description: str
    missing_placeholder_text: str


def load_prompt_templates(project_root=None) -> PromptTemplates:
    cfg = load_config("prompts", project_root)
    return PromptTemplates(
        template_version=cfg["template_version"],
        instruction_a_text=cfg["instruction_templates"]["source"]["text"].strip(),
        instruction_b_text=cfg["instruction_templates"]["paraphrase"]["text"].strip(),
        schema_description=cfg["output_format"]["description"].strip(),
        missing_placeholder_text=cfg["missing_field_variants"]["explicit_placeholder"]["placeholder_text"],
    )
