from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from config import MAX_INSTRUCTION_CHARACTERS
if TYPE_CHECKING:
    from modules.confusion_heatmap import PreparedInstruction

Risk = Literal["Low Risk", "Medium Risk", "High Risk"]
Severity = Literal["Low", "Medium", "High"]
Confusion = Literal["Low", "Medium", "High"]
PERSONA_NAMES = (
    "Beginner",
    "Experienced User",
    "First-Time User",
    "Fast Worker",
    "Detail-Oriented User",
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class PersonaSimulation(StrictModel):
    name: Literal[
        "Beginner",
        "Experienced User",
        "First-Time User",
        "Fast Worker",
        "Detail-Oriented User",
    ]
    interpretation: str = Field(min_length=1)
    misunderstood_steps: list[str]
    possible_mistakes: list[str]
    missing_information: list[str]
    confusion_level: Confusion


class Assumption(StrictModel):
    category: Literal[
        "Tools and resources",
        "Prerequisites",
        "Time or quantity",
        "Terminology",
        "Safety precautions",
        "Starting or ending conditions",
        "Other",
    ]
    reason: str = Field(min_length=1)
    suggested_correction: str = Field(min_length=1)
    risk_level: Risk


class FailureScenario(StrictModel):
    scenario: str = Field(min_length=1)
    triggering_condition: str = Field(min_length=1)
    possible_consequence: str = Field(min_length=1)
    severity: Severity
    prevention_recommendation: str = Field(min_length=1)


class HeatmapAssessment(StrictModel):
    sentence_index: int = Field(ge=0)
    risk_level: Risk
    confusion_reason: str = Field(min_length=1)
    recommended_correction: str = Field(min_length=1)


class InstructionEvaluation(StrictModel):
    clarity_score: int = Field(ge=0, le=100)
    ambiguity_level: Confusion
    missing_information: list[str]
    execution_risks: list[str]
    rationale: str = Field(min_length=1)


class AnalysisResult(StrictModel):
    summary: str = Field(min_length=1)
    persona_simulations: list[PersonaSimulation] = Field(min_length=5, max_length=5)
    assumptions: list[Assumption]
    failure_scenarios: list[FailureScenario]
    confusion_heatmap: list[HeatmapAssessment] = Field(min_length=1, max_length=50)
    repaired_steps: list[str] = Field(min_length=1)
    confirmation_needed: list[str]
    changes_made: list[str] = Field(min_length=1)
    evaluation_before: InstructionEvaluation
    evaluation_after: InstructionEvaluation


class InputValidationError(ValueError):
    """An instruction is outside supported input limits."""


class ResponseValidationError(ValueError):
    """A model response is malformed or incomplete."""


def validate_instruction_length(instruction: str) -> None:
    if len(instruction) > MAX_INSTRUCTION_CHARACTERS:
        raise InputValidationError(
            f"Keep the instruction to {MAX_INSTRUCTION_CHARACTERS:,} characters or fewer."
        )


def validate_analysis_json(response_text: str, prepared: PreparedInstruction) -> AnalysisResult:
    validate_instruction_length(prepared.original)
    try:
        result = AnalysisResult.model_validate_json(response_text)
    except (ValidationError, ValueError) as exc:
        raise ResponseValidationError("The structured response did not match the required schema.") from exc

    returned_personas = tuple(item.name for item in result.persona_simulations)
    if returned_personas != PERSONA_NAMES:
        raise ResponseValidationError("The response did not include the five required personas in order.")

    expected_indices = tuple(range(len(prepared.sentences)))
    returned_indices = tuple(item.sentence_index for item in result.confusion_heatmap)
    if returned_indices != expected_indices:
        raise ResponseValidationError("The response did not assess every sentence exactly once.")
    return result
