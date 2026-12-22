from __future__ import annotations

import re
from dataclasses import dataclass

from config import MAX_INSTRUCTION_SENTENCES
from utils.validators import InputValidationError, validate_instruction_length

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|[\r\n]+")


@dataclass(frozen=True)
class PreparedInstruction:
    original: str
    sentences: tuple[str, ...]


def preprocess_instruction(instruction: str) -> PreparedInstruction:
    normalized = instruction.strip()
    if not normalized:
        raise InputValidationError("Enter an instruction before starting an analysis.")
    validate_instruction_length(normalized)

    pieces = tuple(part.strip() for part in _SENTENCE_BOUNDARY.split(normalized) if part.strip())
    if len(pieces) > MAX_INSTRUCTION_SENTENCES:
        raise InputValidationError(
            f"Keep the instruction to {MAX_INSTRUCTION_SENTENCES} sentences or fewer."
        )
    return PreparedInstruction(original=normalized, sentences=pieces)


HEATMAP_INSTRUCTIONS = """
For every supplied sentence index, return exactly one risk assessment using that index.
Classify it as High Risk, Medium Risk, or Low Risk. Explain the confusion and recommend
a specific correction. Assess the sentence in context, not merely its grammar.
""".strip()
