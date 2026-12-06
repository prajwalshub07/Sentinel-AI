
import json
import unittest

from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

from backend.app.core.event_schema import (
    EventCategory,
    SecurityEvent,
    Severity,
)
from backend.app.ml.anomaly_detector import (
    AnomalyDetectionError,
    AnomalyDetectorConfig,
    AnomalyResult,
    InsufficientTrainingDataError,
    IsolationForestAnomalyDetector,
    ModelNotFittedError,
)


def make_event(
    index=0,
    *,
    source="sshd",
    category=EventCategory.AUTHENTICATION,
    event_type="SSH_AUTH_FAILURE",
    severity=Severity.LOW,
    source_ip="203.0.113.10",
    username="alice",
    metadata=None,
):
    """Create a valid security event for testing."""
    timestamp = datetime(
        2026, 12, 1, tzinfo=timezone.utc
    ) + timedelta(minutes=index)

    return SecurityEvent(
        source=source,
        category=category,
        event_type=event_type,
        message=f"Test security event {index}",
        severity=severity,
        timestamp=timestamp,
        source_ip=source_ip,
        username=username,
        metadata=metadata if metadata is not None else {},
    )


def make_training_events(count=30):
    """Create a varied baseline dataset."""
    events = []

    for index in range(count):
        if index % 3 == 0:
            category = EventCategory.AUTHENTICATION
            event_type = "SSH_AUTH_FAILURE"
            severity = Severity.LOW
        else:
            category = EventCategory.NETWORK
            event_type = "NETWORK_CONNECTION"
            severity = Severity.INFO

        events.append(
            make_event(
                index,
                category=category,
                event_type=event_type,
                severity=severity,
                source_ip=f"203.0.113.{10 + index % 3}",
                username=f"user{index % 4}",
                metadata={
                    "failed_attempts": index % 5,
                    "port": 22,
                },
            )
        )

    return events


class TestAnomalyDetectorConfig(unittest.TestCase):

    def test_default_configuration(self):
        config = AnomalyDetectorConfig()

        self.assertEqual(config.contamination, 0.05)
        self.assertEqual(config.n_estimators, 100)
        self.assertEqual(config.max_samples, "auto")
        self.assertEqual(config.min_training_samples, 20)
        self.assertEqual(config.random_state, 42)

    def test_accepts_valid_custom_configuration(self):
        config = AnomalyDetectorConfig(
            contamination=0.1,
            n_estimators=150,
            max_samples=25,
            min_training_samples=10,
            random_state=7,
        )

        self.assertEqual(config.contamination, 0.1)
        self.assertEqual(config.n_estimators, 150)

    def test_rejects_zero_contamination(self):
        with self.assertRaises(ValueError):
            AnomalyDetectorConfig(contamination=0)

    def test_rejects_excessive_contamination(self):
        with self.assertRaises(ValueError):
            AnomalyDetectorConfig(contamination=0.8)

    def test_rejects_invalid_estimator_count(self):
        with self.assertRaises(ValueError):
            AnomalyDetectorConfig(n_estimators=0)

    def test_rejects_invalid_max_samples(self):
        with self.assertRaises(ValueError):
            AnomalyDetectorConfig(max_samples=-1)

    def test_rejects_invalid_minimum_training_size(self):
        with self.assertRaises(ValueError):
            AnomalyDetectorConfig(min_training_samples=1)

    def test_rejects_invalid_random_state(self):
        with self.assertRaises(ValueError):
            AnomalyDetectorConfig(random_state="invalid")


class TestIsolationForestAnomalyDetector(unittest.TestCase):

    def setUp(self):
        self.config = AnomalyDetectorConfig(
            contamination=0.1,
            n_estimators=50,
            min_training_samples=10,
            random_state=42,
        )

        self.events = make_training_events()

        self.detector = IsolationForestAnomalyDetector(
            config=self.config
        )

    def test_rejects_invalid_configuration_object(self):
        with self.assertRaises(TypeError):
            IsolationForestAnomalyDetector(config="invalid")

    def test_detector_starts_unfitted(self):
        self.assertFalse(self.detector.is_fitted)

    def test_fit_requires_minimum_training_data(self):
        with self.assertRaises(InsufficientTrainingDataError):
            self.detector.fit(self.events[:5])

    def test_fit_rejects_string_collection(self):
        with self.assertRaises(AnomalyDetectionError):
            self.detector.fit("not a collection of events")

    def test_fit_rejects_invalid_event_objects(self):
        with self.assertRaises(AnomalyDetectionError):
            self.detector.fit([object()])

    def test_fit_accepts_generator(self):
        generated_events = (
            event for event in make_training_events(20)
        )

        returned_detector = self.detector.fit(generated_events)

        self.assertIs(returned_detector, self.detector)
        self.assertTrue(self.detector.is_fitted)

    def test_fit_sets_fitted_state(self):
        self.detector.fit(self.events)

        self.assertTrue(self.detector.is_fitted)

    def test_detect_rejects_unfitted_model(self):
        with self.assertRaises(ModelNotFittedError):
            self.detector.detect(self.events)

    def test_detect_returns_one_result_per_event(self):
        self.detector.fit(self.events)

        results = self.detector.detect(self.events[:8])

        self.assertEqual(len(results), 8)
        self.assertTrue(
            all(isinstance(result, AnomalyResult) for result in results)
        )

    def test_detect_handles_empty_batch(self):
        self.detector.fit(self.events)

        self.assertEqual(self.detector.detect([]), [])

    def test_detect_rejects_invalid_event_objects(self):
        self.detector.fit(self.events)

        with self.assertRaises(AnomalyDetectionError):
            self.detector.detect([object()])

    def test_results_contain_correct_event_identifiers(self):
        self.detector.fit(self.events)

        selected_events = self.events[:5]
        results = self.detector.detect(selected_events)

        expected_ids = [event.event_id for event in selected_events]
        actual_ids = [result.event_id for result in results]

        self.assertEqual(actual_ids, expected_ids)

    def test_anomaly_scores_are_finite(self):
        self.detector.fit(self.events)

        results = self.detector.detect(self.events)

        for result in results:
            self.assertTrue(
                isinstance(result.anomaly_score, float)
            )
            self.assertTrue(
                __import__("math").isfinite(result.anomaly_score)
            )

    def test_results_have_boolean_predictions(self):
        self.detector.fit(self.events)

        results = self.detector.detect(self.events)

        for result in results:
            self.assertIsInstance(result.is_anomaly, bool)

    def test_result_serialization_is_json_compatible(self):
        self.detector.fit(self.events)

        result = self.detector.detect(self.events[:1])[0]

        serialized = json.dumps(result.to_dict())

        self.assertIsInstance(serialized, str)

    def test_result_is_immutable(self):
        self.detector.fit(self.events)

        result = self.detector.detect(self.events[:1])[0]

        with self.assertRaises(FrozenInstanceError):
            result.is_anomaly = True

    def test_handles_missing_optional_event_fields(self):
        events = make_training_events()

        events[0] = make_event(
            0,
            source_ip=None,
            username=None,
        )

        self.detector.fit(events)

        results = self.detector.detect(events[:1])

        self.assertEqual(len(results), 1)
        self.assertIsNone(results[0].source_ip)

    def test_handles_numeric_metadata(self):
        events = make_training_events()

        events[0] = make_event(
            0,
            metadata={
                "failed_attempts": 5,
                "enabled": True,
                "response_time": 0.75,
            },
        )

        self.detector.fit(events)

        results = self.detector.detect(events[:1])

        self.assertEqual(len(results), 1)

    def test_fixed_random_state_produces_reproducible_scores(self):
        first_detector = IsolationForestAnomalyDetector(
            config=self.config
        )
        second_detector = IsolationForestAnomalyDetector(
            config=self.config
        )

        first_detector.fit(self.events)
        second_detector.fit(self.events)

        first_results = first_detector.detect(self.events[:10])
        second_results = second_detector.detect(self.events[:10])

        first_scores = [
            result.anomaly_score for result in first_results
        ]
        second_scores = [
            result.anomaly_score for result in second_results
        ]

        self.assertEqual(first_scores, second_scores)

    def test_failed_training_preserves_existing_model(self):
        self.detector.fit(self.events)

        previous_results = self.detector.detect(self.events[:5])

        with self.assertRaises(InsufficientTrainingDataError):
            self.detector.fit(self.events[:2])

        self.assertTrue(self.detector.is_fitted)

        current_results = self.detector.detect(self.events[:5])

        self.assertEqual(
            [r.anomaly_score for r in previous_results],
            [r.anomaly_score for r in current_results],
        )


if __name__ == "__main__":
    unittest.main()
