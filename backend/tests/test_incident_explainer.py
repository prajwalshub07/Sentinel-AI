
import json
import os
import unittest

from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from backend.app.core.event_schema import (
    EventCategory,
    SecurityEvent,
    Severity,
)
from backend.app.ai.incident_explainer import (
    IncidentExplanation,
    IncidentExplainer,
    IncidentExplainerConfig,
    InvalidLLMResponseError,
    LLMRequestError,
    LLMResponseError,
    MissingAPIKeyError,
)


def make_event():
    return SecurityEvent(
        source="sshd",
        category=EventCategory.AUTHENTICATION,
        event_type="SSH_AUTH_FAILURE",
        message="Failed SSH authentication",
        severity=Severity.LOW,
        timestamp=datetime(2026, 12, 1, tzinfo=timezone.utc),
        source_ip="203.0.113.10",
        username="alice",
        metadata={"attempts": 5},
    )


def make_report():
    return {
        "summary": "Repeated failed SSH authentication was detected.",
        "likely_cause": "The source may be attempting password guessing.",
        "potential_impact": "An account could be compromised if attempts succeed.",
        "severity": "HIGH",
        "confidence": 0.85,
        "evidence": [
            "Five failed SSH authentication attempts were recorded."
        ],
        "recommended_actions": [
            "Review authentication logs.",
            "Check for successful logins from the source IP.",
        ],
        "limitations": [
            "No successful login evidence was supplied."
        ],
    }


def make_api_response(content=None):
    if content is None:
        content = json.dumps(make_report())

    return json.dumps({
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": content,
                }
            }
        ]
    }).encode("utf-8")


class TestIncidentExplainerConfig(unittest.TestCase):

    def test_default_configuration(self):
        config = IncidentExplainerConfig(api_key="test-key")

        self.assertEqual(
            config.base_url,
            "https://api.openai.com/v1",
        )
        self.assertEqual(config.model, "gpt-4o-mini")
        self.assertEqual(config.timeout_seconds, 30.0)
        self.assertEqual(config.max_tokens, 1200)

    def test_accepts_custom_provider_configuration(self):
        config = IncidentExplainerConfig(
            api_key="test-key",
            base_url="https://example.com/v1",
            model="custom-model",
        )

        self.assertEqual(config.base_url, "https://example.com/v1")
        self.assertEqual(config.model, "custom-model")

    def test_rejects_invalid_base_url(self):
        with self.assertRaises(ValueError):
            IncidentExplainerConfig(
                api_key="test-key",
                base_url="not-a-url",
            )

    def test_rejects_non_http_base_url(self):
        with self.assertRaises(ValueError):
            IncidentExplainerConfig(
                api_key="test-key",
                base_url="ftp://example.com",
            )

    def test_rejects_empty_model(self):
        with self.assertRaises(ValueError):
            IncidentExplainerConfig(
                api_key="test-key",
                model=" ",
            )

    def test_rejects_invalid_timeout(self):
        with self.assertRaises(ValueError):
            IncidentExplainerConfig(
                api_key="test-key",
                timeout_seconds=0,
            )

    def test_rejects_invalid_token_limit(self):
        with self.assertRaises(ValueError):
            IncidentExplainerConfig(
                api_key="test-key",
                max_tokens=0,
            )

    def test_rejects_invalid_related_event_limit(self):
        with self.assertRaises(ValueError):
            IncidentExplainerConfig(
                api_key="test-key",
                max_related_events=-1,
            )

    def test_api_key_is_not_in_configuration_repr(self):
        config = IncidentExplainerConfig(api_key="secret-value")

        self.assertNotIn("secret-value", repr(config))

    def test_reads_configuration_from_environment(self):
        with patch.dict(
            os.environ,
            {
                "SENTINEL_LLM_API_KEY": "environment-key",
                "SENTINEL_LLM_BASE_URL": "https://example.com/v1",
                "SENTINEL_LLM_MODEL": "test-model",
            },
            clear=True,
        ):
            config = IncidentExplainerConfig.from_env()

        self.assertEqual(config.api_key, "environment-key")
        self.assertEqual(config.base_url, "https://example.com/v1")
        self.assertEqual(config.model, "test-model")


class TestIncidentExplainer(unittest.TestCase):

    def setUp(self):
        self.config = IncidentExplainerConfig(
            api_key="test-api-key",
            base_url="https://example.com/v1",
            model="test-model",
        )
        self.explainer = IncidentExplainer(self.config)
        self.alert = {
            "type": "SSH_BRUTE_FORCE",
            "severity": "HIGH",
            "source_ip": "203.0.113.10",
            "failed_attempts": 5,
            "message": "Multiple failed SSH logins detected.",
        }

    def test_rejects_invalid_configuration_object(self):
        with self.assertRaises(TypeError):
            IncidentExplainer(config="invalid")

    def test_rejects_missing_api_key(self):
        explainer = IncidentExplainer(
            IncidentExplainerConfig(api_key=None)
        )

        with self.assertRaises(MissingAPIKeyError):
            explainer.explain(self.alert)

    def test_rejects_empty_alert(self):
        with self.assertRaises(ValueError):
            self.explainer.explain({})

    def test_rejects_non_mapping_alert(self):
        with self.assertRaises(ValueError):
            self.explainer.explain("invalid")

    def test_rejects_string_as_related_events(self):
        with self.assertRaises(ValueError):
            self.explainer._prepare_payload(
                self.alert,
                "invalid",
            )

    def test_rejects_invalid_related_event(self):
        with self.assertRaises(ValueError):
            self.explainer._prepare_payload(
                self.alert,
                [object()],
            )

    def test_rejects_too_many_related_events(self):
        explainer = IncidentExplainer(
            IncidentExplainerConfig(
                api_key="test-key",
                max_related_events=1,
            )
        )

        with self.assertRaises(ValueError):
            explainer._prepare_payload(
                self.alert,
                [make_event(), make_event()],
            )

    def test_sanitizes_sensitive_mapping_keys(self):
        payload = self.explainer._prepare_payload(
            {
                **self.alert,
                "password": "do-not-send",
                "api_key": "private-key",
            },
            None,
        )

        self.assertNotIn("password", payload["alert"])
        self.assertNotIn("api_key", payload["alert"])

    def test_accepts_security_event_objects(self):
        payload = self.explainer._prepare_payload(
            self.alert,
            [make_event()],
        )

        self.assertEqual(len(payload["related_events"]), 1)
        self.assertEqual(
            payload["related_events"][0]["event_type"],
            "SSH_AUTH_FAILURE",
        )

    def test_rejects_excessive_input_size(self):
        explainer = IncidentExplainer(
            IncidentExplainerConfig(
                api_key="test-key",
                max_input_chars=100,
            )
        )

        with self.assertRaises(ValueError):
            explainer._prepare_payload(
                {
                    "message": "A" * 500,
                },
                None,
            )

    @patch("backend.app.ai.incident_explainer.urlopen")
    def test_generates_valid_incident_explanation(self, mock_urlopen):
        mock_urlopen.return_value = BytesIO(make_api_response())

        result = self.explainer.explain(self.alert)

        self.assertIsInstance(result, IncidentExplanation)
        self.assertEqual(result.severity, "HIGH")
        self.assertEqual(result.confidence, 0.85)
        self.assertEqual(len(result.recommended_actions), 2)
        self.assertEqual(result.model, "test-model")

    @patch("backend.app.ai.incident_explainer.urlopen")
    def test_sends_correct_api_request(self, mock_urlopen):
        mock_urlopen.return_value = BytesIO(make_api_response())

        self.explainer.explain(self.alert)

        request = mock_urlopen.call_args.args[0]

        self.assertEqual(
            request.full_url,
            "https://example.com/v1/chat/completions",
        )
        self.assertEqual(
            request.get_header("Authorization"),
            "Bearer test-api-key",
        )
        self.assertEqual(
            request.get_header("User-agent"),
            "SentinelAI/1.0",
        )
        self.assertEqual(request.get_method(), "POST")

        body = json.loads(request.data.decode("utf-8"))

        self.assertEqual(body["model"], "test-model")
        self.assertEqual(len(body["messages"]), 2)

    @patch("backend.app.ai.incident_explainer.urlopen")
    def test_passes_related_events_to_provider(self, mock_urlopen):
        mock_urlopen.return_value = BytesIO(make_api_response())

        self.explainer.explain(
            self.alert,
            related_events=[make_event()],
        )

        request = mock_urlopen.call_args.args[0]
        body = json.loads(request.data.decode("utf-8"))
        user_message = body["messages"][1]["content"]

        self.assertIn("SSH_AUTH_FAILURE", user_message)

    @patch("backend.app.ai.incident_explainer.urlopen")
    def test_handles_http_error(self, mock_urlopen):
        mock_urlopen.side_effect = HTTPError(
            "https://example.com",
            401,
            "Unauthorised",
            {},
            BytesIO(b""),
        )

        with self.assertRaises(LLMRequestError) as context:
            self.explainer.explain(self.alert)

        self.assertIn("401", str(context.exception))
        self.assertNotIn("test-api-key", str(context.exception))

    @patch("backend.app.ai.incident_explainer.urlopen")
    def test_handles_network_error(self, mock_urlopen):
        mock_urlopen.side_effect = URLError("Connection failed")

        with self.assertRaises(LLMRequestError):
            self.explainer.explain(self.alert)

    @patch("backend.app.ai.incident_explainer.urlopen")
    def test_handles_invalid_provider_json(self, mock_urlopen):
        mock_urlopen.return_value = BytesIO(b"not-json")

        with self.assertRaises(LLMResponseError):
            self.explainer.explain(self.alert)

    @patch("backend.app.ai.incident_explainer.urlopen")
    def test_handles_missing_message_content(self, mock_urlopen):
        mock_urlopen.return_value = BytesIO(
            json.dumps({"choices": []}).encode("utf-8")
        )

        with self.assertRaises(LLMResponseError):
            self.explainer.explain(self.alert)

    @patch("backend.app.ai.incident_explainer.urlopen")
    def test_handles_invalid_model_json(self, mock_urlopen):
        mock_urlopen.return_value = BytesIO(
            make_api_response("This is not JSON")
        )

        with self.assertRaises(InvalidLLMResponseError):
            self.explainer.explain(self.alert)

    @patch("backend.app.ai.incident_explainer.urlopen")
    def test_rejects_invalid_model_severity(self, mock_urlopen):
        report = make_report()
        report["severity"] = "UNKNOWN"

        mock_urlopen.return_value = BytesIO(
            make_api_response(json.dumps(report))
        )

        with self.assertRaises(InvalidLLMResponseError):
            self.explainer.explain(self.alert)

    @patch("backend.app.ai.incident_explainer.urlopen")
    def test_rejects_invalid_confidence(self, mock_urlopen):
        report = make_report()
        report["confidence"] = 1.5

        mock_urlopen.return_value = BytesIO(
            make_api_response(json.dumps(report))
        )

        with self.assertRaises(InvalidLLMResponseError):
            self.explainer.explain(self.alert)

    @patch("backend.app.ai.incident_explainer.urlopen")
    def test_rejects_missing_recommended_actions(self, mock_urlopen):
        report = make_report()
        report["recommended_actions"] = []

        mock_urlopen.return_value = BytesIO(
            make_api_response(json.dumps(report))
        )

        with self.assertRaises(InvalidLLMResponseError):
            self.explainer.explain(self.alert)

    @patch("backend.app.ai.incident_explainer.urlopen")
    def test_supports_text_content_parts(self, mock_urlopen):
        content = json.dumps(make_report())

        response = {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "text", "text": content}
                        ]
                    }
                }
            ]
        }

        mock_urlopen.return_value = BytesIO(
            json.dumps(response).encode("utf-8")
        )

        result = self.explainer.explain(self.alert)

        self.assertEqual(result.severity, "HIGH")

    @patch("backend.app.ai.incident_explainer.urlopen")
    def test_result_is_json_serializable(self, mock_urlopen):
        mock_urlopen.return_value = BytesIO(make_api_response())

        result = self.explainer.explain(self.alert)

        serialized = json.dumps(result.to_dict())

        self.assertIsInstance(serialized, str)

    @patch("backend.app.ai.incident_explainer.urlopen")
    def test_result_is_immutable(self, mock_urlopen):
        mock_urlopen.return_value = BytesIO(make_api_response())

        result = self.explainer.explain(self.alert)

        with self.assertRaises(FrozenInstanceError):
            result.severity = "LOW"

    @patch("backend.app.ai.incident_explainer.urlopen")
    def test_serialized_lists_are_independent(self, mock_urlopen):
        mock_urlopen.return_value = BytesIO(make_api_response())

        result = self.explainer.explain(self.alert)

        first = result.to_dict()
        first["evidence"].append("Changed")

        second = result.to_dict()

        self.assertNotIn("Changed", second["evidence"])


if __name__ == "__main__":
    unittest.main()
