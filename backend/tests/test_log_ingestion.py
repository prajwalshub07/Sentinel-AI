
import gzip
import json
import tempfile
import unittest

from pathlib import Path

from backend.app.core.event_schema import (
    EventCategory,
    EventSchemaError,
    Severity,
)
from backend.app.core.log_parser import LogFileNotFoundError
from backend.app.core.log_ingestion import (
    LogIngestionConfig,
    LogIngestionService,
    ingest_log_file,
)
from backend.app.detection.ssh_detector import SSHDetectorConfig


class TestLogIngestion(unittest.TestCase):

    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_directory.name)

        self.log_file = self.directory / "auth.log"

        self.entries = [
            (
                f"2026-12-07T00:00:0{second}+00:00 "
                f"server sshd[1234]: Failed password for admin "
                f"from 192.0.2.10 port 22 ssh2"
            )
            for second in range(5)
        ]

        self.log_file.write_text(
            "\n".join(self.entries) + "\n",
            encoding="utf-8",
        )

        self.config = LogIngestionConfig(
            ssh_detector=SSHDetectorConfig(
                threshold=5,
                window_seconds=300,
            ),
            max_events_to_retain=100,
        )

        self.service = LogIngestionService(
            config=self.config
        )

    def tearDown(self):
        self.temp_directory.cleanup()

    def test_ingests_valid_authentication_events(self):
        result = self.service.ingest_file(self.log_file)

        self.assertEqual(result.events_detected, 5)
        self.assertEqual(result.events_returned, 5)
        self.assertEqual(result.events_omitted, 0)

    def test_creates_correct_security_event(self):
        result = self.service.ingest_file(self.log_file)

        event = result.events[0]

        self.assertEqual(event.source, "sshd")
        self.assertEqual(
            event.category,
            EventCategory.AUTHENTICATION,
        )
        self.assertEqual(
            event.event_type,
            "SSH_AUTH_FAILURE",
        )
        self.assertEqual(
            event.severity,
            Severity.LOW,
        )
        self.assertEqual(event.username, "admin")
        self.assertEqual(event.source_ip, "192.0.2.10")

    def test_creates_event_metadata(self):
        result = self.service.ingest_file(self.log_file)

        metadata = result.events[0].metadata

        self.assertEqual(metadata["detection_source"], "ssh")
        self.assertEqual(
            metadata["original_event_type"],
            "SSH_AUTH_FAILURE",
        )
        self.assertEqual(
            metadata["source_file"],
            str(self.log_file),
        )

    def test_detects_ssh_brute_force(self):
        result = self.service.ingest_file(self.log_file)

        self.assertEqual(result.alert_count, 1)

        alert = result.alerts[0]

        self.assertEqual(
            alert["type"],
            "SSH_BRUTE_FORCE",
        )
        self.assertEqual(
            alert["source_ip"],
            "192.0.2.10",
        )
        self.assertEqual(
            alert["failed_attempts"],
            5,
        )

    def test_counts_all_processed_lines(self):
        lines = [
            self.entries[0],
            "An unrelated system log entry",
            "Malformed authentication entry",
            self.entries[1],
        ]

        self.log_file.write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8",
        )

        result = self.service.ingest_file(self.log_file)

        self.assertEqual(result.lines_processed, 4)
        self.assertEqual(result.events_detected, 2)

    def test_ignores_unrelated_log_entries(self):
        self.log_file.write_text(
            "System startup completed\n"
            "Network interface activated\n",
            encoding="utf-8",
        )

        result = self.service.ingest_file(self.log_file)

        self.assertEqual(result.events_detected, 0)
        self.assertEqual(result.events_returned, 0)
        self.assertEqual(result.alert_count, 0)

    def test_respects_event_retention_limit(self):
        limited_config = LogIngestionConfig(
            ssh_detector=SSHDetectorConfig(
                threshold=5,
                window_seconds=300,
            ),
            max_events_to_retain=2,
        )

        service = LogIngestionService(
            config=limited_config
        )

        result = service.ingest_file(self.log_file)

        self.assertEqual(result.events_detected, 5)
        self.assertEqual(result.events_returned, 2)
        self.assertEqual(result.events_omitted, 3)

    def test_retention_limit_does_not_stop_detection(self):
        limited_config = LogIngestionConfig(
            ssh_detector=SSHDetectorConfig(
                threshold=5,
                window_seconds=300,
            ),
            max_events_to_retain=1,
        )

        service = LogIngestionService(
            config=limited_config
        )

        result = service.ingest_file(self.log_file)

        self.assertEqual(result.events_returned, 1)
        self.assertEqual(result.events_detected, 5)
        self.assertEqual(result.alert_count, 1)

    def test_handles_empty_log_file(self):
        self.log_file.write_text("", encoding="utf-8")

        result = self.service.ingest_file(self.log_file)

        self.assertEqual(result.lines_processed, 0)
        self.assertEqual(result.events_detected, 0)
        self.assertEqual(result.events_returned, 0)
        self.assertEqual(result.alert_count, 0)

    def test_supports_gzip_log_files(self):
        gzip_file = self.directory / "auth.log.gz"

        with gzip.open(
            gzip_file,
            "wt",
            encoding="utf-8",
        ) as compressed_file:
            compressed_file.write(
                "\n".join(self.entries) + "\n"
            )

        result = self.service.ingest_file(gzip_file)

        self.assertEqual(result.events_detected, 5)
        self.assertEqual(result.alert_count, 1)

    def test_propagates_missing_file_error(self):
        missing_file = self.directory / "missing.log"

        with self.assertRaises(LogFileNotFoundError):
            self.service.ingest_file(missing_file)

    def test_rejects_invalid_path_type(self):
        with self.assertRaises(TypeError):
            self.service.ingest_file(123)

    def test_rejects_empty_path(self):
        with self.assertRaises(ValueError):
            self.service.ingest_file(" ")

    def test_rejects_invalid_retention_limit(self):
        with self.assertRaises(ValueError):
            LogIngestionConfig(
                max_events_to_retain=0
            )

        with self.assertRaises(ValueError):
            LogIngestionConfig(
                max_events_to_retain=True
            )

    def test_rejects_invalid_detector_configuration(self):
        with self.assertRaises(TypeError):
            LogIngestionConfig(
                ssh_detector="invalid"
            )

    def test_rejects_invalid_parser_dependency(self):
        with self.assertRaises(TypeError):
            LogIngestionService(
                parser="invalid"
            )

    def test_rejects_invalid_service_configuration(self):
        with self.assertRaises(TypeError):
            LogIngestionService(
                config="invalid"
            )

    def test_result_contains_serializable_data(self):
        result = self.service.ingest_file(self.log_file)

        serialized = json.dumps(result.to_dict())

        self.assertIsInstance(serialized, str)

    def test_result_reports_correct_statistics(self):
        result = self.service.ingest_file(self.log_file)

        self.assertEqual(result.lines_processed, 5)
        self.assertEqual(result.events_detected, 5)
        self.assertEqual(result.events_returned, 5)
        self.assertEqual(result.events_omitted, 0)
        self.assertEqual(result.alert_count, 1)

    def test_convenience_function(self):
        result = ingest_log_file(
            self.log_file,
            config=self.config,
        )

        self.assertEqual(result.events_detected, 5)
        self.assertEqual(result.alert_count, 1)

    def test_source_file_is_not_modified(self):
        original_contents = self.log_file.read_bytes()

        self.service.ingest_file(self.log_file)

        self.assertEqual(
            self.log_file.read_bytes(),
            original_contents,
        )

    def test_serialized_result_is_independent(self):
        result = self.service.ingest_file(self.log_file)

        serialized = result.to_dict()
        serialized["events"][0]["metadata"]["source_file"] = (
            "modified.log"
        )

        self.assertEqual(
            result.events[0].metadata["source_file"],
            str(self.log_file),
        )


if __name__ == "__main__":
    unittest.main()
