from __future__ import annotations

EVALUATION_INSTRUCTIONS = """
Evaluate both the original and your revised instruction with the same rubric. Use an integer
clarity score from 0 to 100, a Low/Medium/High ambiguity level, remaining missing information,
potential execution risks, and a concise rationale. Base scores on the actual supplied text;
do not force the revised score to be higher. A rewrite may still have unresolved risks.
""".strip()


def improvement_percentage(before: int, after: int) -> float:
    """Return relative clarity-score change; negative values are valid."""
    if before < 0 or after < 0:
        raise ValueError("Clarity scores cannot be negative.")
    if before == 0:
        return 0.0 if after == 0 else float(after)
    return ((after - before) / before) * 100
