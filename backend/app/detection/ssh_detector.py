
"""
Sentinel AI - SSH Brute-Force Detection Engine

Purpose:
    Parse Linux SSH authentication logs and identify suspicious
    concentrations of failed authentication attempts.

Supported log formats:
    - Traditional Linux syslog timestamps
    - ISO 8601 timestamps
    - OpenSSH failed password events
    - OpenSSH failed public-key events
    - PAM authentication failure events

Dependencies:
    Python standard library only.

Limitations:
    This module analyzes supplied log entries. It does not collect
    logs, monitor files continuously, or independently establish
    that an attack has occurred.
"""

from __future__ import annotations

import ipaddress
import re

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, Any


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

@dataclass(frozen=True)
class SSHDetectorConfig:
    """Configuration for SSH brute-force detection."""

    threshold: int = 5
    window_seconds: int = 300

    def __post_init__(self) -> None:
        if isinstance(self.threshold, bool) or self.threshold < 1:
            raise ValueError("Threshold must be a positive integer.")

        if isinstance(self.window_seconds, bool) or self.window_seconds < 1:
            raise ValueError("Window duration must be a positive integer.")


# ---------------------------------------------------------
# REGULAR EXPRESSIONS
# ---------------------------------------------------------

ISO_TIMESTAMP_PATTERN = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2}T\S+)"
)

SYSLOG_TIMESTAMP_PATTERN = re.compile(
    r"^(?P<timestamp>[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})"
)

FAILED_SSH_PATTERN = re.compile(
    r"Failed\s+"
    r"(?:password|publickey|keyboard-interactive/pam)"
    r"\s+for\s+"
    r"(?:(?:invalid\s+user)\s+)?"
    r"(?P<username>\S+)\s+"
    r"from\s+"
    r"(?P<ip>\S+)",
    re.IGNORECASE,
)

PAM_FAILURE_PATTERN = re.compile(
    r"authentication failure;.*?"
    r"rhost=(?P<ip>\S+).*?"
    r"user=(?P<username>\S+)",
    re.IGNORECASE,
)


# ---------------------------------------------------------
# TIMESTAMP PARSING
# ---------------------------------------------------------

def parse_log_timestamp(log_entry: str) -> datetime | None:
    """
    Extract and normalize a log timestamp to UTC.

    Supports ISO 8601 and traditional syslog timestamps.

    Traditional syslog timestamps do not contain a year or
    timezone. The current local year and system timezone are
    therefore used as an approximation.
    """

    iso_match = ISO_TIMESTAMP_PATTERN.match(log_entry)

    if iso_match:
        raw_timestamp = iso_match.group("timestamp")

        try:
            timestamp = datetime.fromisoformat(
                raw_timestamp.replace("Z", "+00:00")
            )

            if timestamp.tzinfo is None:
                timestamp = timestamp.astimezone()

            return timestamp.astimezone(timezone.utc)

        except ValueError:
            return None

    syslog_match = SYSLOG_TIMESTAMP_PATTERN.match(log_entry)

    if syslog_match:
        raw_timestamp = syslog_match.group("timestamp")
        current_year = datetime.now().year

        try:
            timestamp = datetime.strptime(
                f"{current_year} {raw_timestamp}",
                "%Y %b %d %H:%M:%S",
            )

            timestamp = timestamp.astimezone(timezone.utc)

            # Handle logs around a year boundary.
            now = datetime.now(timezone.utc)

            if timestamp > now + timedelta(days=180):
                timestamp = timestamp.replace(year=current_year - 1)

            return timestamp

        except ValueError:
            return None

    return None


# ---------------------------------------------------------
# IP ADDRESS VALIDATION
# ---------------------------------------------------------

def validate_ip_address(raw_ip: str) -> str | None:
    """
    Validate and normalize an IPv4 or IPv6 address.

    Returns:
        Normalized IP address, or None if invalid.
    """

    cleaned_ip = raw_ip.strip().strip("[]").rstrip(",;")

    try:
        address = ipaddress.ip_address(cleaned_ip)

        return str(address)

    except ValueError:
        return None


# ---------------------------------------------------------
# SSH EVENT EXTRACTION
# ---------------------------------------------------------

def extract_failed_ssh_event(
    log_entry: str,
) -> dict[str, Any] | None:
    """
    Extract a failed SSH authentication event.

    Returns:
        Dictionary containing timestamp, username and source IP.

        Returns None if the log entry is not a supported,
        timestamped failed authentication event.
    """

    if not isinstance(log_entry, str):
        return None

    timestamp = parse_log_timestamp(log_entry)

    if timestamp is None:
        return None

    match = FAILED_SSH_PATTERN.search(log_entry)

    if match is None:
        match = PAM_FAILURE_PATTERN.search(log_entry)

    if match is None:
        return None

    username = match.group("username").strip()
    source_ip = validate_ip_address(match.group("ip"))

    if not username or source_ip is None:
        return None

    return {
        "timestamp": timestamp,
        "username": username,
        "source_ip": source_ip,
        "event_type": "SSH_AUTH_FAILURE",
    }


# ---------------------------------------------------------
# DETECTION ENGINE
# ---------------------------------------------------------

def detect_ssh_brute_force(
    log_entries: Iterable[str],
    threshold: int | None = None,
    window_seconds: int | None = None,
    config: SSHDetectorConfig | None = None,
) -> list[dict[str, Any]]:
    """
    Detect possible SSH brute-force activity.

    Events are grouped by source IP and analyzed using a
    sliding time window.

    Args:
        log_entries:
            Iterable of Linux authentication log entries.

        threshold:
            Minimum failed attempts required to trigger an alert.

        window_seconds:
            Time window in which the failures must occur.

        config:
            Optional SSHDetectorConfig instance.

    Returns:
        List of structured security alerts.

    Raises:
        TypeError:
            If log_entries is not iterable.

        ValueError:
            If threshold or window_seconds is invalid.
    """

    if config is not None and (
        threshold is not None or window_seconds is not None
    ):
        raise ValueError(
            "Use either config or individual settings, not both."
        )

    if config is None:
        config = SSHDetectorConfig(
            threshold=5 if threshold is None else threshold,
            window_seconds=(
                300 if window_seconds is None else window_seconds
            ),
        )

    if isinstance(log_entries, (str, bytes)):
        raise TypeError(
            "log_entries must be an iterable of log lines, "
            "not a single string."
        )

    try:
        entries = iter(log_entries)
    except TypeError as exc:
        raise TypeError(
            "log_entries must be an iterable of strings."
        ) from exc

    events_by_ip: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # -----------------------------------------------------
    # STEP 1: PARSE LOG ENTRIES
    # -----------------------------------------------------

    for entry in entries:

        event = extract_failed_ssh_event(entry)

        if event is None:
            continue

        events_by_ip[event["source_ip"]].append(event)

    alerts: list[dict[str, Any]] = []

    # -----------------------------------------------------
    # STEP 2: ANALYZE EACH SOURCE IP
    # -----------------------------------------------------

    for source_ip, events in events_by_ip.items():

        events.sort(key=lambda event: event["timestamp"])

        left = 0
        best_window: list[dict[str, Any]] = []

        for right in range(len(events)):

            current_timestamp = events[right]["timestamp"]

            # Remove events outside the detection window.
            while (
                left <= right
                and (
                    current_timestamp - events[left]["timestamp"]
                ).total_seconds() > config.window_seconds
            ):
                left += 1

            current_window = events[left:right + 1]

            if len(current_window) > len(best_window):
                best_window = current_window

        # -------------------------------------------------
        # STEP 3: APPLY DETECTION THRESHOLD
        # -------------------------------------------------

        if len(best_window) < config.threshold:
            continue

        usernames = sorted({
            event["username"]
            for event in best_window
        })

        first_seen = best_window[0]["timestamp"]
        last_seen = best_window[-1]["timestamp"]

        alerts.append({
            "type": "SSH_BRUTE_FORCE",
            "severity": "HIGH",
            "source_ip": source_ip,
            "failed_attempts": len(best_window),
            "threshold": config.threshold,
            "window_seconds": config.window_seconds,
            "targeted_usernames": usernames,
            "first_seen": first_seen.isoformat(),
            "last_seen": last_seen.isoformat(),
            "message": (
                f"Possible SSH brute-force activity detected "
                f"from {source_ip}: "
                f"{len(best_window)} failed authentication "
                f"attempts within {config.window_seconds} seconds."
            ),
        })

    # -----------------------------------------------------
    # STEP 4: ORDER ALERTS
    # -----------------------------------------------------

    alerts.sort(
        key=lambda alert: alert["failed_attempts"],
        reverse=True,
    )

    return alerts
