
"""Automated tests for the Sentinel AI SSH detector."""

import unittest

from datetime import datetime, timezone

from backend.app.detection.ssh_detector import (
    SSHDetectorConfig,
    detect_ssh_brute_force,
    extract_failed_ssh_event,
    validate_ip_address,
)


def make_log(timestamp, message):
    """Create a timestamped authentication log entry."""
    return f"{timestamp} {message}"


class TestSSHDetector(unittest.TestCase):

    def setUp(self):
        self.base_time = "2026-12-07T10:00:00Z"

    def test_detects_brute_force_attack(self):
        logs = [
            make_log(
                f"2026-12-07T10:0{i}:00Z",
                f"sshd[123]: Failed password for root from 192.0.2.10 port 22 ssh2",
            )
            for i in range(5)
        ]

        alerts = detect_ssh_brute_force(logs)

        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["source_ip"], "192.0.2.10")
        self.assertEqual(alerts[0]["failed_attempts"], 5)
        self.assertEqual(alerts[0]["severity"], "HIGH")

    def test_ignores_attempts_below_threshold(self):
        logs = [
            make_log(
                f"2026-12-07T10:0{i}:00Z",
                "sshd[123]: Failed password for root from 192.0.2.10 port 22 ssh2",
            )
            for i in range(4)
        ]

        alerts = detect_ssh_brute_force(logs)

        self.assertEqual(alerts, [])

    def test_detects_invalid_username_attempts(self):
        logs = [
            make_log(
                f"2026-12-07T10:0{i}:00Z",
                "sshd[123]: Failed password for invalid user admin from 192.0.2.20 port 22 ssh2",
            )
            for i in range(5)
        ]

        alerts = detect_ssh_brute_force(logs)

        self.assertEqual(len(alerts), 1)
        self.assertIn("admin", alerts[0]["targeted_usernames"])

    def test_detects_public_key_failures(self):
        logs = [
            make_log(
                f"2026-12-07T10:0{i}:00Z",
                "sshd[123]: Failed publickey for root from 192.0.2.30 port 22 ssh2",
            )
            for i in range(5)
        ]

        alerts = detect_ssh_brute_force(logs)

        self.assertEqual(len(alerts), 1)

    def test_respects_time_window(self):
        logs = [
            make_log(
                f"2026-12-07T10:{i * 10:02d}:00Z",
                "sshd[123]: Failed password for root from 192.0.2.40 port 22 ssh2",
            )
            for i in range(5)
        ]

        alerts = detect_ssh_brute_force(
            logs,
            threshold=5,
            window_seconds=60,
        )

        self.assertEqual(alerts, [])

    def test_detects_separate_source_ips(self):
        logs = []

        for i in range(5):
            logs.append(
                make_log(
                    f"2026-12-07T10:0{i}:00Z",
                    "sshd[123]: Failed password for root from 192.0.2.50 port 22 ssh2",
                )
            )

            logs.append(
                make_log(
                    f"2026-12-07T10:0{i}:00Z",
                    "sshd[123]: Failed password for root from 192.0.2.60 port 22 ssh2",
                )
            )

        alerts = detect_ssh_brute_force(logs)

        self.assertEqual(len(alerts), 2)

    def test_extracts_valid_event(self):
        log = make_log(
            self.base_time,
            "sshd[123]: Failed password for root from 192.0.2.70 port 22 ssh2",
        )

        event = extract_failed_ssh_event(log)

        self.assertIsNotNone(event)
        self.assertEqual(event["username"], "root")
        self.assertEqual(event["source_ip"], "192.0.2.70")
        self.assertEqual(event["event_type"], "SSH_AUTH_FAILURE")

    def test_rejects_invalid_ip(self):
        self.assertIsNone(
            validate_ip_address("999.999.999.999")
        )

    def test_accepts_ipv6(self):
        self.assertEqual(
            validate_ip_address("2001:db8::1"),
            "2001:db8::1",
        )

    def test_ignores_malformed_log(self):
        logs = [
            "This is not a valid authentication log",
            "Failed password for root from invalid-ip port 22",
        ]

        alerts = detect_ssh_brute_force(logs)

        self.assertEqual(alerts, [])

    def test_rejects_invalid_configuration(self):
        with self.assertRaises(ValueError):
            SSHDetectorConfig(threshold=0)

        with self.assertRaises(ValueError):
            SSHDetectorConfig(window_seconds=0)

    def test_rejects_string_instead_of_log_collection(self):
        with self.assertRaises(TypeError):
            detect_ssh_brute_force("single log entry")

    def test_empty_logs_return_no_alerts(self):
        self.assertEqual(
            detect_ssh_brute_force([]),
            [],
        )


if __name__ == "__main__":
    unittest.main()
