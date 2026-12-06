
"""
Sentinel AI - Security Event Schema

Provides a validated, immutable and standardized structure for
security events across log ingestion, detection, machine learning,
AI analysis and reporting.

This module uses Python's standard library only.
"""

from __future__ import annotations

import ipaddress
import math
import uuid

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping


# ============================================================
# EXCEPTIONS
# ============================================================

class EventSchemaError(ValueError):
    """Raised when a security event contains invalid data."""


# ============================================================
# EVENT CLASSIFICATIONS
# ============================================================

class EventCategory(str, Enum):
    """Broad classifications for security events."""

    AUTHENTICATION = "authentication"
    NETWORK = "network"
    PROCESS = "process"
    FILESYSTEM = "filesystem"
    SYSTEM = "system"
    APPLICATION = "application"


class Severity(str, Enum):
    """Standardized security event severity levels."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


# ============================================================
# VALIDATION HELPERS
# ============================================================

def _validate_required_string(
    value: Any,
    field_name: str,
) -> str:
    """Validate and normalize a required non-empty string."""

    if not isinstance(value, str):
        raise EventSchemaError(
            f"{field_name} must be a string."
        )

    value = value.strip()

    if not value:
        raise EventSchemaError(
            f"{field_name} cannot be empty."
        )

    return value


def _normalize_timestamp(value: datetime) -> datetime:
    """Validate a timezone-aware timestamp and normalize it to UTC."""

    if not isinstance(value, datetime):
        raise EventSchemaError(
            "timestamp must be a datetime object."
        )

    if value.tzinfo is None or value.utcoffset() is None:
        raise EventSchemaError(
            "timestamp must include timezone information."
        )

    return value.astimezone(timezone.utc)


def _normalize_ip(value: str | None) -> str | None:
    """Validate an IPv4 or IPv6 address and return canonical notation."""

    if value is None:
        return None

    if not isinstance(value, str):
        raise EventSchemaError(
            "source_ip must be a string or None."
        )

    value = value.strip()

    if not value:
        return None

    try:
        return str(ipaddress.ip_address(value))

    except ValueError as exc:
        raise EventSchemaError(
            f"Invalid source IP address: {value}"
        ) from exc


# ============================================================
# IMMUTABLE JSON METADATA
# ============================================================

def _freeze_json(
    value: Any,
    active_ids: set[int] | None = None,
) -> Any:
    """
    Recursively validate and freeze JSON-compatible values.

    Dictionaries become read-only mappings.
    Lists and tuples become immutable tuples.
    Primitive JSON values remain unchanged.

    Circular references and unsupported values are rejected.
    """

    if active_ids is None:
        active_ids = set()

    # Immutable JSON primitive values.
    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        if not math.isfinite(value):
            raise EventSchemaError(
                "Metadata cannot contain NaN or infinity."
            )

        return value

    # Recursively freeze mapping objects.
    if isinstance(value, Mapping):
        object_id = id(value)

        if object_id in active_ids:
            raise EventSchemaError(
                "Metadata cannot contain circular references."
            )

        active_ids.add(object_id)

        try:
            frozen_mapping = {}

            for key, item in value.items():
                if not isinstance(key, str):
                    raise EventSchemaError(
                        "Metadata dictionary keys must be strings."
                    )

                frozen_mapping[key] = _freeze_json(
                    item,
                    active_ids,
                )

            return MappingProxyType(frozen_mapping)

        finally:
            active_ids.remove(object_id)

    # Lists and tuples are converted into immutable tuples.
    if isinstance(value, (list, tuple)):
        object_id = id(value)

        if object_id in active_ids:
            raise EventSchemaError(
                "Metadata cannot contain circular references."
            )

        active_ids.add(object_id)

        try:
            return tuple(
                _freeze_json(item, active_ids)
                for item in value
            )

        finally:
            active_ids.remove(object_id)

    raise EventSchemaError(
        f"Unsupported metadata value type: {type(value).__name__}."
    )


def _thaw_json(value: Any) -> Any:
    """
    Convert immutable metadata into independent JSON-compatible data.

    Mapping objects become dictionaries.
    Tuples become lists.
    """

    if isinstance(value, Mapping):
        return {
            key: _thaw_json(item)
            for key, item in value.items()
        }

    if isinstance(value, tuple):
        return [
            _thaw_json(item)
            for item in value
        ]

    return value


def _normalize_metadata(
    metadata: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Validate metadata and return an immutable representation."""

    if not isinstance(metadata, Mapping):
        raise EventSchemaError(
            "metadata must be a mapping."
        )

    try:
        return _freeze_json(metadata)

    except RecursionError as exc:
        raise EventSchemaError(
            "Metadata nesting exceeds the supported depth."
        ) from exc


# ============================================================
# SECURITY EVENT MODEL
# ============================================================

@dataclass(frozen=True, slots=True)
class SecurityEvent:
    """
    Standardized immutable security event used throughout Sentinel AI.

    Attributes:
        source:
            Origin of the event, such as sshd or auth.log.

        category:
            Broad classification of the security event.

        event_type:
            Specific event description.

        message:
            Human-readable event description.

        severity:
            Importance of the event.

        timestamp:
            Time when the event occurred, normalized to UTC.

        event_id:
            Unique UUID identifying the event.

        source_ip:
            Optional originating IPv4 or IPv6 address.

        username:
            Optional associated username.

        metadata:
            Additional validated and immutable JSON-compatible data.
    """

    # Required fields.
    source: str
    category: EventCategory
    event_type: str
    message: str

    # Optional fields with defaults.
    severity: Severity = Severity.INFO

    timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    event_id: str = field(
        default_factory=lambda: str(uuid.uuid4())
    )

    source_ip: str | None = None
    username: str | None = None

    metadata: Mapping[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        """Validate and normalize all event fields."""

        # Validate required strings.
        object.__setattr__(
            self,
            "source",
            _validate_required_string(
                self.source,
                "source",
            ),
        )

        object.__setattr__(
            self,
            "event_type",
            _validate_required_string(
                self.event_type,
                "event_type",
            ),
        )

        object.__setattr__(
            self,
            "message",
            _validate_required_string(
                self.message,
                "message",
            ),
        )

        # Validate event category.
        if not isinstance(self.category, EventCategory):
            raise EventSchemaError(
                "category must be an EventCategory value."
            )

        # Validate severity.
        if not isinstance(self.severity, Severity):
            raise EventSchemaError(
                "severity must be a Severity value."
            )

        # Normalize timestamp to UTC.
        object.__setattr__(
            self,
            "timestamp",
            _normalize_timestamp(self.timestamp),
        )

        # Validate and canonicalize UUID.
        event_id = _validate_required_string(
            self.event_id,
            "event_id",
        )

        try:
            normalized_id = str(uuid.UUID(event_id))

        except ValueError as exc:
            raise EventSchemaError(
                "event_id must be a valid UUID."
            ) from exc

        object.__setattr__(
            self,
            "event_id",
            normalized_id,
        )

        # Validate source IP.
        object.__setattr__(
            self,
            "source_ip",
            _normalize_ip(self.source_ip),
        )

        # Validate optional username.
        if self.username is not None:
            object.__setattr__(
                self,
                "username",
                _validate_required_string(
                    self.username,
                    "username",
                ),
            )

        # Validate and freeze metadata.
        object.__setattr__(
            self,
            "metadata",
            _normalize_metadata(self.metadata),
        )

    # --------------------------------------------------------
    # SERIALIZATION
    # --------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the event into an independent JSON-compatible dictionary.
        """

        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp.isoformat(),
            "source": self.source,
            "category": self.category.value,
            "event_type": self.event_type,
            "severity": self.severity.value,
            "message": self.message,
            "source_ip": self.source_ip,
            "username": self.username,
            "metadata": _thaw_json(self.metadata),
        }

    def to_json(self) -> str:
        """Serialize the event into a JSON string."""

        import json

        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            allow_nan=False,
        )

    # --------------------------------------------------------
    # DESERIALIZATION
    # --------------------------------------------------------

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
    ) -> SecurityEvent:
        """
        Construct a validated SecurityEvent from a dictionary.

        Missing optional fields receive their default values.
        Unknown additional fields are ignored.
        """

        if not isinstance(data, Mapping):
            raise EventSchemaError(
                "Event data must be a mapping."
            )

        required_fields = {
            "source",
            "category",
            "event_type",
            "message",
        }

        missing_fields = required_fields - data.keys()

        if missing_fields:
            missing = ", ".join(sorted(missing_fields))

            raise EventSchemaError(
                f"Missing required fields: {missing}"
            )

        try:
            timestamp = data.get("timestamp")

            # Support ISO 8601 timestamps, including UTC Z notation.
            if isinstance(timestamp, str):
                if timestamp.endswith("Z"):
                    timestamp = (
                        timestamp[:-1] + "+00:00"
                    )

                timestamp = datetime.fromisoformat(timestamp)

            return cls(
                event_id=data.get(
                    "event_id",
                    str(uuid.uuid4()),
                ),

                timestamp=(
                    timestamp
                    if timestamp is not None
                    else datetime.now(timezone.utc)
                ),

                source=data["source"],

                category=EventCategory(
                    data["category"]
                ),

                event_type=data["event_type"],

                severity=Severity(
                    data.get(
                        "severity",
                        Severity.INFO.value,
                    )
                ),

                message=data["message"],

                source_ip=data.get("source_ip"),

                username=data.get("username"),

                metadata=data.get("metadata", {}),
            )

        except EventSchemaError:
            raise

        except (ValueError, TypeError, KeyError) as exc:
            raise EventSchemaError(
                f"Unable to construct security event: {exc}"
            ) from exc
