
"""
Sentinel AI - Log Ingestion Service

Purpose:
    Connect the authentication log parser, security event schema,
    and SSH brute-force detection engine into one ingestion workflow.

Features:
    - Streams log files without loading the entire file into memory.
    - Converts recognised SSH authentication failures into SecurityEvent objects.
    - Detects possible SSH brute-force activity.
    - Supports plain-text and gzip files through LogParser.
    - Limits retained event objects to control memory usage.
    - Continues analysing the complete input even when the retention
      limit is reached.
    - Preserves parser and detector exceptions for clear error handling.

This module does not modify source log files.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.app.core.event_schema import (
    EventCategory,
    SecurityEvent,
    Severity,
)
from backend.app.core.log_parser import LogParser
from backend.app.detection.ssh_detector import (
    SSHDetectorConfig,
    detect_ssh_brute_force,
    extract_failed_ssh_event,
)


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

@dataclass(frozen=True, slots=True)
class LogIngestionConfig:
    """Configuration for the log ingestion workflow."""

    ssh_detector: SSHDetectorConfig = field(
        default_factory=SSHDetectorConfig
    )
    max_events_to_retain: int = 10000

    def __post_init__(self) -> None:
        if not isinstance(self.ssh_detector, SSHDetectorConfig):
            raise TypeError(
                "ssh_detector must be an SSHDetectorConfig instance."
            )

        if (
            isinstance(self.max_events_to_retain, bool)
            or not isinstance(self.max_events_to_retain, int)
            or self.max_events_to_retain < 1
        ):
            raise ValueError(
                "max_events_to_retain must be a positive integer."
            )


# ---------------------------------------------------------
# INGESTION RESULT
# ---------------------------------------------------------

@dataclass(frozen=True, slots=True)
class LogIngestionResult:
    """
    Result produced after processing one authentication log file.

    Attributes:
        source_file:
            Path of the processed log file.

        lines_processed:
            Number of log entries successfully read.

        events_detected:
            Total number of recognised SSH authentication failures.

        events_returned:
            Number of SecurityEvent objects retained in the result.

        events_omitted:
            Number of recognised events omitted because the retention
            limit was reached.

        events:
            Structured security events.

        alerts:
            SSH detection alerts generated from the complete log stream.
    """

    source_file: str
    lines_processed: int
    events_detected: int
    events_returned: int
    events_omitted: int
    events: tuple[SecurityEvent, ...]
    alerts: tuple[dict[str, Any], ...]

    @property
    def alert_count(self) -> int:
        """Return the number of generated security alerts."""
        return len(self.alerts)

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the result into JSON-compatible data.

        Returned dictionaries are independent copies. Modifying the
        serialized result does not modify the original event objects
        or the stored alert dictionaries.
        """
        return {
            "source_file": self.source_file,
            "lines_processed": self.lines_processed,
            "events_detected": self.events_detected,
            "events_returned": self.events_returned,
            "events_omitted": self.events_omitted,
            "alert_count": self.alert_count,
            "events": [
                event.to_dict()
                for event in self.events
            ],
            "alerts": deepcopy(list(self.alerts)),
        }


# ---------------------------------------------------------
# LOG INGESTION SERVICE
# ---------------------------------------------------------

class LogIngestionService:
    """
    Coordinate authentication log parsing and security detection.

    The service reads each log entry once from the parser. A monitored
    generator creates structured events as entries pass through it,
    while the SSH detector analyses the same stream.

    The detector receives the complete stream even when the number of
    retained SecurityEvent objects reaches its configured limit.
    """

    def __init__(
        self,
        parser: LogParser | None = None,
        config: LogIngestionConfig | None = None,
    ) -> None:
        self.parser = parser or LogParser()
        self.config = config or LogIngestionConfig()

        if not isinstance(self.parser, LogParser):
            raise TypeError(
                "parser must be a LogParser instance."
            )

        if not isinstance(self.config, LogIngestionConfig):
            raise TypeError(
                "config must be a LogIngestionConfig instance."
            )

    # -----------------------------------------------------
    # CONVERT EXTRACTED SSH DATA INTO SECURITY EVENTS
    # -----------------------------------------------------

    @staticmethod
    def _create_security_event(
        extracted_event: dict[str, Any],
        source_file: str,
    ) -> SecurityEvent:
        """
        Convert an extracted SSH failure into a validated event.
        """

        username = extracted_event["username"]
        source_ip = extracted_event["source_ip"]

        return SecurityEvent(
            source="sshd",
            category=EventCategory.AUTHENTICATION,
            event_type="SSH_AUTH_FAILURE",
            message=(
                f"Failed SSH authentication for user "
                f"'{username}' from {source_ip}."
            ),
            severity=Severity.LOW,
            timestamp=extracted_event["timestamp"],
            source_ip=source_ip,
            username=username,
            metadata={
                "detection_source": "ssh",
                "original_event_type": extracted_event["event_type"],
                "source_file": source_file,
            },
        )

    # -----------------------------------------------------
    # INGEST A LOG FILE
    # -----------------------------------------------------

    def ingest_file(
        self,
        file_path: str | Path,
    ) -> LogIngestionResult:
        """
        Process an authentication log file.

        Workflow:
            1. Stream log entries through LogParser.
            2. Count successfully read entries.
            3. Extract supported SSH authentication failures.
            4. Convert recognised failures into SecurityEvent objects.
            5. Apply the configured event-retention limit.
            6. Run SSH brute-force detection against the complete stream.
            7. Return a structured LogIngestionResult.

        Raises:
            TypeError:
                If the supplied path has an unsupported type.

            ValueError:
                If the supplied path is empty.

            LogParserError:
                If the parser cannot access or read the file.

            EventSchemaError:
                If a recognised event cannot satisfy the event schema.

            ValueError:
                If detector configuration is invalid.
        """

        if not isinstance(file_path, (str, Path)):
            raise TypeError(
                "file_path must be a string or pathlib.Path."
            )

        if isinstance(file_path, str) and not file_path.strip():
            raise ValueError("file_path cannot be empty.")

        source_file = str(Path(file_path).expanduser())

        retained_events: list[SecurityEvent] = []

        counters = {
            "lines_processed": 0,
            "events_detected": 0,
            "events_omitted": 0,
        }

        # -------------------------------------------------
        # MONITORED STREAM
        # -------------------------------------------------

        def monitored_log_stream():
            """
            Stream entries while collecting structured events.

            The generator avoids reading the source file twice.
            """

            for log_entry in self.parser.iter_log_lines(file_path):

                counters["lines_processed"] += 1

                extracted_event = extract_failed_ssh_event(
                    log_entry
                )

                if extracted_event is not None:

                    counters["events_detected"] += 1

                    if (
                        len(retained_events)
                        < self.config.max_events_to_retain
                    ):
                        security_event = self._create_security_event(
                            extracted_event=extracted_event,
                            source_file=source_file,
                        )

                        retained_events.append(security_event)

                    else:
                        counters["events_omitted"] += 1

                yield log_entry

        # -------------------------------------------------
        # RUN DETECTION ON THE COMPLETE STREAM
        # -------------------------------------------------

        alerts = detect_ssh_brute_force(
            log_entries=monitored_log_stream(),
            config=self.config.ssh_detector,
        )

        # -------------------------------------------------
        # BUILD RESULT
        # -------------------------------------------------

        return LogIngestionResult(
            source_file=source_file,
            lines_processed=counters["lines_processed"],
            events_detected=counters["events_detected"],
            events_returned=len(retained_events),
            events_omitted=counters["events_omitted"],
            events=tuple(retained_events),
            alerts=tuple(deepcopy(alerts)),
        )


# ---------------------------------------------------------
# CONVENIENCE FUNCTION
# ---------------------------------------------------------

def ingest_log_file(
    file_path: str | Path,
    config: LogIngestionConfig | None = None,
) -> LogIngestionResult:
    """
    Convenience function for ingesting one authentication log file.

    Example:

        result = ingest_log_file("/var/log/auth.log")

        print(result.to_dict())
    """

    service = LogIngestionService(config=config)

    return service.ingest_file(file_path)
