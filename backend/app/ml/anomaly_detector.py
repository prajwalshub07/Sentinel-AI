
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from datetime import timezone
from enum import Enum
from typing import Any, Iterable, Mapping

from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction import DictVectorizer

from backend.app.core.event_schema import SecurityEvent


class AnomalyDetectionError(Exception):
    """Base exception for anomaly detection errors."""


class InsufficientTrainingDataError(AnomalyDetectionError):
    """Raised when the training dataset is too small."""


class ModelNotFittedError(AnomalyDetectionError):
    """Raised when prediction is attempted before training."""


@dataclass(frozen=True, slots=True)
class AnomalyDetectorConfig:
    contamination: float | str = 0.05
    n_estimators: int = 100
    max_samples: int | str = "auto"
    min_training_samples: int = 20
    random_state: int | None = 42

    def __post_init__(self) -> None:
        if self.contamination != "auto":
            if (
                isinstance(self.contamination, bool)
                or not isinstance(self.contamination, (int, float))
                or not math.isfinite(float(self.contamination))
                or not 0 < self.contamination <= 0.5
            ):
                raise ValueError(
                    "contamination must be 'auto' or a number in (0, 0.5]."
                )

        if (
            isinstance(self.n_estimators, bool)
            or not isinstance(self.n_estimators, int)
            or self.n_estimators < 1
        ):
            raise ValueError("n_estimators must be a positive integer.")

        if self.max_samples != "auto":
            if (
                isinstance(self.max_samples, bool)
                or not isinstance(self.max_samples, int)
                or self.max_samples < 1
            ):
                raise ValueError(
                    "max_samples must be 'auto' or a positive integer."
                )

        if (
            isinstance(self.min_training_samples, bool)
            or not isinstance(self.min_training_samples, int)
            or self.min_training_samples < 2
        ):
            raise ValueError(
                "min_training_samples must be an integer of at least 2."
            )

        if self.random_state is not None and (
            isinstance(self.random_state, bool)
            or not isinstance(self.random_state, int)
        ):
            raise ValueError("random_state must be an integer or None.")


@dataclass(frozen=True, slots=True)
class AnomalyResult:
    event_id: str
    is_anomaly: bool
    anomaly_score: float
    event_type: str
    source_ip: str | None
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "is_anomaly": self.is_anomaly,
            "anomaly_score": self.anomaly_score,
            "event_type": self.event_type,
            "source_ip": self.source_ip,
            "explanation": self.explanation,
        }


def _enum_value(value: Any) -> str:
    """Return a consistent string representation of an enum or value."""
    if isinstance(value, Enum):
        return str(value.value)
    return str(value)


def _prepare_events(
    events: Iterable[SecurityEvent],
) -> list[SecurityEvent]:
    """Materialise and validate a collection of security events."""
    if isinstance(events, (str, bytes)):
        raise AnomalyDetectionError(
            "Events must be an iterable of SecurityEvent objects."
        )

    try:
        prepared = list(events)
    except TypeError as exc:
        raise AnomalyDetectionError(
            "Events must be an iterable of SecurityEvent objects."
        ) from exc

    for index, event in enumerate(prepared):
        if not isinstance(event, SecurityEvent):
            raise AnomalyDetectionError(
                f"Item at index {index} is not a SecurityEvent."
            )

    return prepared


def _extract_features(
    events: list[SecurityEvent],
) -> list[dict[str, float | str]]:
    """
    Convert security events into numeric and categorical ML features.

    Frequency features are calculated relative to the supplied batch.
    Raw usernames and IP addresses are not used as categorical features.
    """
    ip_counts = Counter(
        event.source_ip for event in events if event.source_ip is not None
    )
    username_counts = Counter(
        event.username for event in events if event.username is not None
    )
    type_counts = Counter(event.event_type for event in events)
    source_counts = Counter(event.source for event in events)

    severity_levels = {
        "INFO": 0.0,
        "LOW": 1.0,
        "MEDIUM": 2.0,
        "HIGH": 3.0,
        "CRITICAL": 4.0,
    }

    rows: list[dict[str, float | str]] = []

    for event in events:
        timestamp = event.timestamp.astimezone(timezone.utc)

        hour = timestamp.hour + timestamp.minute / 60.0
        weekday = timestamp.weekday()

        category = _enum_value(event.category)
        severity = _enum_value(event.severity).upper()

        features: dict[str, float | str] = {
            "categorical.source": _enum_value(event.source),
            "categorical.category": category,
            "categorical.event_type": event.event_type,
            "numeric.severity": severity_levels.get(severity, 0.0),
            "numeric.hour_sin": math.sin(2 * math.pi * hour / 24),
            "numeric.hour_cos": math.cos(2 * math.pi * hour / 24),
            "numeric.weekday_sin": math.sin(
                2 * math.pi * weekday / 7
            ),
            "numeric.weekday_cos": math.cos(
                2 * math.pi * weekday / 7
            ),
            "numeric.is_weekend": float(weekday >= 5),
            "numeric.has_source_ip": float(event.source_ip is not None),
            "numeric.has_username": float(event.username is not None),
            "numeric.source_ip_frequency": float(
                ip_counts[event.source_ip]
                if event.source_ip is not None else 0
            ),
            "numeric.username_frequency": float(
                username_counts[event.username]
                if event.username is not None else 0
            ),
            "numeric.event_type_frequency": float(
                type_counts[event.event_type]
            ),
            "numeric.source_frequency": float(
                source_counts[event.source]
            ),
            "numeric.is_authentication": float(
                category.lower() == "authentication"
            ),
            "numeric.is_auth_failure": float(
                any(
                    marker in event.event_type.lower()
                    for marker in ("fail", "failure", "denied")
                )
            ),
        }

        # Include safe, finite numeric metadata as additional features.
        if isinstance(event.metadata, Mapping):
            for key, value in event.metadata.items():
                feature_name = f"metadata.{key}"

                if isinstance(value, bool):
                    features[feature_name] = float(value)

                elif isinstance(value, (int, float)):
                    numeric_value = float(value)

                    if math.isfinite(numeric_value):
                        features[feature_name] = numeric_value

        rows.append(features)

    return rows


class IsolationForestAnomalyDetector:
    """
    Unsupervised anomaly detector for structured security events.

    Train the detector with fit(), then analyse new batches with detect().
    Higher anomaly scores indicate greater deviation from the learned
    baseline. The score is not a probability.
    """

    def __init__(
        self,
        config: AnomalyDetectorConfig | None = None,
    ) -> None:
        if config is not None and not isinstance(
            config, AnomalyDetectorConfig
        ):
            raise TypeError("config must be an AnomalyDetectorConfig.")

        self.config = config or AnomalyDetectorConfig()
        self._vectorizer: DictVectorizer | None = None
        self._model: IsolationForest | None = None

    @property
    def is_fitted(self) -> bool:
        return self._model is not None and self._vectorizer is not None

    def fit(
        self,
        events: Iterable[SecurityEvent],
    ) -> IsolationForestAnomalyDetector:
        """Train the model using a baseline collection of events."""
        prepared = _prepare_events(events)

        if len(prepared) < self.config.min_training_samples:
            raise InsufficientTrainingDataError(
                f"At least {self.config.min_training_samples} training "
                f"events are required; received {len(prepared)}."
            )

        features = _extract_features(prepared)

        # Build local objects first so a failed training attempt does not
        # replace an already working model.
        vectorizer = DictVectorizer(sparse=True)
        matrix = vectorizer.fit_transform(features)

        model = IsolationForest(
            n_estimators=self.config.n_estimators,
            contamination=self.config.contamination,
            max_samples=self.config.max_samples,
            random_state=self.config.random_state,
            n_jobs=1,
        )

        model.fit(matrix)

        self._vectorizer = vectorizer
        self._model = model

        return self

    def detect(
        self,
        events: Iterable[SecurityEvent],
    ) -> list[AnomalyResult]:
        """Score a batch of events against the trained baseline."""
        if not self.is_fitted:
            raise ModelNotFittedError(
                "The anomaly detector must be fitted before detection."
            )

        prepared = _prepare_events(events)

        if not prepared:
            return []

        assert self._vectorizer is not None
        assert self._model is not None

        features = _extract_features(prepared)
        matrix = self._vectorizer.transform(features)

        predictions = self._model.predict(matrix)
        decision_scores = self._model.decision_function(matrix)

        results: list[AnomalyResult] = []

        for event, prediction, decision_score in zip(
            prepared, predictions, decision_scores
        ):
            is_anomaly = bool(prediction == -1)
            anomaly_score = float(-decision_score)

            if is_anomaly:
                explanation = (
                    "This event differs from patterns learned "
                    "during model training."
                )
            else:
                explanation = (
                    "This event is consistent with the learned baseline."
                )

            results.append(
                AnomalyResult(
                    event_id=event.event_id,
                    is_anomaly=is_anomaly,
                    anomaly_score=anomaly_score,
                    event_type=event.event_type,
                    source_ip=event.source_ip,
                    explanation=explanation,
                )
            )

        return results
