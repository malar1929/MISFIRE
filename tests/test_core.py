from __future__ import annotations

import json
import unittest

import httpx
from groq import APIStatusError

from modules.analyzer import AnalysisError, _raise_safe_api_error, _response_schema_for_prompt
from modules.confusion_heatmap import preprocess_instruction
from modules.evaluator import improvement_percentage
from utils.groq_client import GroqConfigurationError, create_groq_client
from utils.validators import (
    InputValidationError,
    ResponseValidationError,
    validate_analysis_json,
)


class PreprocessingTests(unittest.TestCase):
    def test_empty_input_is_rejected(self) -> None:
        with self.assertRaises(InputValidationError):
            preprocess_instruction(" \n ")

    def test_sentences_are_split_and_trimmed(self) -> None:
        prepared = preprocess_instruction("  Gather tools. Start the task!\nRecord the result.  ")
        self.assertEqual(prepared.original, "Gather tools. Start the task!\nRecord the result.")
        self.assertEqual(
            prepared.sentences,
            ("Gather tools.", "Start the task!", "Record the result."),
        )

    def test_sentence_limit_is_enforced(self) -> None:
        instruction = " ".join(f"Step {index}." for index in range(51))
        with self.assertRaises(InputValidationError):
            preprocess_instruction(instruction)

    def test_character_limit_is_enforced_before_analysis(self) -> None:
        with self.assertRaises(InputValidationError):
            preprocess_instruction("a" * 12_001)


class ResponseValidationTests(unittest.TestCase):
    def test_groq_prompt_schema_inlines_definitions_and_requires_object_fields(self) -> None:
        schema = _response_schema_for_prompt()

        def verify(node: object) -> None:
            if isinstance(node, dict):
                self.assertNotIn("$ref", node)
                if node.get("type") == "object":
                    properties = node.get("properties", {})
                    self.assertIs(node.get("additionalProperties"), False)
                    self.assertEqual(set(node.get("required", [])), set(properties))
                for value in node.values():
                    verify(value)
            elif isinstance(node, list):
                for value in node:
                    verify(value)

        verify(schema)

    def test_malformed_json_is_rejected(self) -> None:
        prepared = preprocess_instruction("Gather tools.")
        with self.assertRaises(ResponseValidationError):
            validate_analysis_json("{not-json", prepared)

    def test_incomplete_heatmap_is_rejected(self) -> None:
        prepared = preprocess_instruction("Gather tools. Start the task.")
        payload = {
            "summary": "A concise summary.",
            "persona_simulations": [
                {
                    "name": name,
                    "interpretation": "The reader follows the instruction.",
                    "misunderstood_steps": [],
                    "possible_mistakes": [],
                    "missing_information": [],
                    "confusion_level": "Low",
                }
                for name in (
                    "Beginner",
                    "Experienced User",
                    "First-Time User",
                    "Fast Worker",
                    "Detail-Oriented User",
                )
            ],
            "assumptions": [],
            "failure_scenarios": [],
            "confusion_heatmap": [
                {
                    "sentence_index": 0,
                    "risk_level": "Low Risk",
                    "confusion_reason": "The action is direct.",
                    "recommended_correction": "No change needed.",
                }
            ],
            "repaired_steps": ["Gather the tools."],
            "confirmation_needed": [],
            "changes_made": ["Made the action explicit."],
            "evaluation_before": {
                "clarity_score": 70,
                "ambiguity_level": "Medium",
                "missing_information": [],
                "execution_risks": [],
                "rationale": "The sequence is brief.",
            },
            "evaluation_after": {
                "clarity_score": 80,
                "ambiguity_level": "Low",
                "missing_information": [],
                "execution_risks": [],
                "rationale": "The action is explicit.",
            },
        }
        with self.assertRaises(ResponseValidationError):
            validate_analysis_json(json.dumps(payload), prepared)

class EvaluationTests(unittest.TestCase):
    def test_relative_clarity_change_uses_real_scores(self) -> None:
        self.assertAlmostEqual(improvement_percentage(40, 60), 50.0)
        self.assertAlmostEqual(improvement_percentage(60, 40), -100 / 3)

    def test_zero_baseline_is_handled(self) -> None:
        self.assertEqual(improvement_percentage(0, 0), 0.0)
        self.assertEqual(improvement_percentage(0, 12), 12.0)


class ApiErrorMappingTests(unittest.TestCase):
    @staticmethod
    def api_error(status: int, body: dict[str, object] | None = None) -> APIStatusError:
        response = httpx.Response(
            status,
            request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
        )
        return APIStatusError(
            "provider error details are private",
            response=response,
            body=body or {},
        )

    def test_unauthorized_error_is_actionable_without_provider_details(self) -> None:
        with self.assertRaises(AnalysisError) as raised:
            raise _raise_safe_api_error(self.api_error(401))
        self.assertIn("GROQ_API_KEY", str(raised.exception))

    def test_quota_error_is_actionable(self) -> None:
        with self.assertRaises(AnalysisError) as raised:
            raise _raise_safe_api_error(self.api_error(429))
        self.assertIn("HTTP 429", str(raised.exception))

    def test_schema_rejection_is_actionable_without_provider_details(self) -> None:
        error = self.api_error(400, {"error": {"code": "json_validate_failed"}})
        with self.assertRaises(AnalysisError) as raised:
            raise _raise_safe_api_error(error)
        self.assertIn("JSON schema", str(raised.exception))
        self.assertNotIn("provider error details are private", str(raised.exception))

    def test_forbidden_error_is_actionable_and_sanitized(self) -> None:
        with self.assertRaises(AnalysisError) as raised:
            raise _raise_safe_api_error(self.api_error(403))
        message = str(raised.exception)
        self.assertIn("HTTP 403", message)
        self.assertNotIn("provider error details are private", message)

    def test_missing_api_key_is_actionable(self) -> None:
        from unittest.mock import patch

        with patch("utils.groq_client.GROQ_API_KEY", ""):
            with self.assertRaises(GroqConfigurationError) as raised:
                create_groq_client()
        self.assertIn("GROQ_API_KEY", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
