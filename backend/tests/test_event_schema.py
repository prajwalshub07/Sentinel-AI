
import json
import unittest

from datetime import datetime, timedelta, timezone
from uuid import UUID

from backend.app.core.event_schema import (
    EventCategory,
    EventSchemaError,
    SecurityEvent,
    Severity,
)


class TestSecurityEvent(unittest.TestCase):

    def setUp(self):
        self.event = SecurityEvent(
            source="sshd",
            category=EventCategory.AUTHENTICATION,
            event_type="failed_login",
            message="Failed SSH login attempt",
            severity=Severity.HIGH,
            source_ip="192.168.1.100",
            username="admin",
            metadata={
                "port": 22,
                "attempt": 3,
            },
        )

    def test_creates_valid_event(self):
        self.assertEqual(self.event.source, "sshd")
        self.assertEqual(
            self.event.category,
            EventCategory.AUTHENTICATION,
        )
        self.assertEqual(self.event.severity, Severity.HIGH)

    def test_generates_valid_uuid(self):
        parsed_uuid = UUID(self.event.event_id)
        self.assertEqual(str(parsed_uuid), self.event.event_id)

    def test_generates_unique_event_ids(self):
        another_event = SecurityEvent(
            source="sshd",
            category=EventCategory.AUTHENTICATION,
            event_type="failed_login",
            message="Another failed login",
        )

        self.assertNotEqual(
            self.event.event_id,
            another_event.event_id,
        )

    def test_default_timestamp_is_utc(self):
        event = SecurityEvent(
            source="system",
            category=EventCategory.SYSTEM,
            event_type="system_event",
            message="System event",
        )

        self.assertEqual(event.timestamp.tzinfo, timezone.utc)

    def test_normalizes_timestamp_to_utc(self):
        offset = timezone(timedelta(hours=5, minutes=30))

        timestamp = datetime(
            2026, 12, 7, 12, 0, tzinfo=offset
        )

        event = SecurityEvent(
            source="system",
            category=EventCategory.SYSTEM,
            event_type="system_event",
            message="System event",
            timestamp=timestamp,
        )

        self.assertEqual(event.timestamp.tzinfo, timezone.utc)
        self.assertEqual(event.timestamp.hour, 6)
        self.assertEqual(event.timestamp.minute, 30)

    def test_rejects_naive_timestamp(self):
        with self.assertRaises(EventSchemaError):
            SecurityEvent(
                source="system",
                category=EventCategory.SYSTEM,
                event_type="system_event",
                message="System event",
                timestamp=datetime(2026, 12, 7),
            )

    def test_rejects_invalid_timestamp_type(self):
        with self.assertRaises(EventSchemaError):
            SecurityEvent(
                source="system",
                category=EventCategory.SYSTEM,
                event_type="system_event",
                message="System event",
                timestamp="2026-12-07",
            )

    def test_normalizes_ipv4_address(self):
        self.assertEqual(
            self.event.source_ip,
            "192.168.1.100",
        )

    def test_normalizes_ipv6_address(self):
        event = SecurityEvent(
            source="firewall",
            category=EventCategory.NETWORK,
            event_type="connection",
            message="Network connection",
            source_ip="2001:0db8:0000:0000:0000:0000:0000:0001",
        )

        self.assertEqual(
            event.source_ip,
            "2001:db8::1",
        )

    def test_rejects_invalid_ip_address(self):
        with self.assertRaises(EventSchemaError):
            SecurityEvent(
                source="sshd",
                category=EventCategory.AUTHENTICATION,
                event_type="failed_login",
                message="Failed login",
                source_ip="999.999.999.999",
            )

    def test_accepts_missing_source_ip(self):
        event = SecurityEvent(
            source="system",
            category=EventCategory.SYSTEM,
            event_type="system_event",
            message="System event",
        )

        self.assertIsNone(event.source_ip)

    def test_normalizes_empty_source_ip(self):
        event = SecurityEvent(
            source="system",
            category=EventCategory.SYSTEM,
            event_type="system_event",
            message="System event",
            source_ip=" ",
        )

        self.assertIsNone(event.source_ip)

    def test_rejects_empty_required_strings(self):
        for field_name in ("source", "event_type", "message"):
            with self.subTest(field=field_name):
                arguments = {
                    "source": "sshd",
                    "category": EventCategory.AUTHENTICATION,
                    "event_type": "failed_login",
                    "message": "Failed login",
                }

                arguments[field_name] = " "

                with self.assertRaises(EventSchemaError):
                    SecurityEvent(**arguments)

    def test_rejects_invalid_category(self):
        with self.assertRaises(EventSchemaError):
            SecurityEvent(
                source="sshd",
                category="unknown",
                event_type="failed_login",
                message="Failed login",
            )

    def test_rejects_invalid_severity(self):
        with self.assertRaises(EventSchemaError):
            SecurityEvent(
                source="sshd",
                category=EventCategory.AUTHENTICATION,
                event_type="failed_login",
                message="Failed login",
                severity="extreme",
            )

    def test_rejects_non_json_metadata(self):
        with self.assertRaises(EventSchemaError):
            SecurityEvent(
                source="sshd",
                category=EventCategory.AUTHENTICATION,
                event_type="failed_login",
                message="Failed login",
                metadata={"invalid": object()},
            )

    def test_rejects_nan_metadata(self):
        with self.assertRaises(EventSchemaError):
            SecurityEvent(
                source="sshd",
                category=EventCategory.AUTHENTICATION,
                event_type="failed_login",
                message="Failed login",
                metadata={"score": float("nan")},
            )

    def test_to_dict_returns_json_compatible_data(self):
        event_data = self.event.to_dict()

        self.assertEqual(event_data["source"], "sshd")
        self.assertEqual(
            event_data["category"],
            "authentication",
        )
        self.assertEqual(event_data["severity"], "high")

        json.dumps(event_data)

    def test_to_json_returns_valid_json(self):
        serialized = self.event.to_json()
        parsed = json.loads(serialized)

        self.assertEqual(
            parsed["event_id"],
            self.event.event_id,
        )

    def test_from_dict_reconstructs_event(self):
        reconstructed = SecurityEvent.from_dict(
            self.event.to_dict()
        )

        self.assertEqual(
            reconstructed.event_id,
            self.event.event_id,
        )
        self.assertEqual(
            reconstructed.source,
            self.event.source,
        )
        self.assertEqual(
            reconstructed.category,
            self.event.category,
        )
        self.assertEqual(
            reconstructed.metadata,
            self.event.metadata,
        )

    def test_from_dict_accepts_iso_timestamp(self):
        event_data = self.event.to_dict()

        reconstructed = SecurityEvent.from_dict(event_data)

        self.assertEqual(
            reconstructed.timestamp,
            self.event.timestamp,
        )

    def test_from_dict_rejects_missing_fields(self):
        with self.assertRaises(EventSchemaError):
            SecurityEvent.from_dict({
                "source": "sshd",
            })

    def test_from_dict_rejects_invalid_category(self):
        event_data = self.event.to_dict()
        event_data["category"] = "unknown"

        with self.assertRaises(EventSchemaError):
            SecurityEvent.from_dict(event_data)

    def test_from_dict_rejects_non_mapping_input(self):
        with self.assertRaises(EventSchemaError):
            SecurityEvent.from_dict("invalid")

    def test_event_is_frozen(self):
        with self.assertRaises(AttributeError):
            self.event.source = "firewall"

    # Metadata immutability tests

    def test_metadata_cannot_be_modified(self):
        with self.assertRaises(TypeError):
            self.event.metadata["new_key"] = "value"

    def test_nested_metadata_cannot_be_modified(self):
        event = SecurityEvent(
            source="sshd",
            category=EventCategory.AUTHENTICATION,
            event_type="failed_login",
            message="Failed login",
            metadata={
                "details": {"attempts": 3},
                "ports": [22, 443],
            },
        )

        with self.assertRaises(TypeError):
            event.metadata["details"]["attempts"] = 10

        with self.assertRaises(AttributeError):
            event.metadata["ports"].append(8080)

    def test_to_dict_returns_independent_metadata(self):
        event_data = self.event.to_dict()
        event_data["metadata"]["attempt"] = 999

        self.assertEqual(self.event.metadata["attempt"], 3)


if __name__ == "__main__":
    unittest.main()
