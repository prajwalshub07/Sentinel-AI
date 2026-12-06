
"""
Sentinel AI - Authentication Log Parser

Purpose:
    Safely read Linux authentication logs and provide a
    memory-efficient stream of log entries to detection modules.

Supported formats:
    - Plain text logs
    - .log files
    - .txt files
    - Gzip-compressed .gz files

Design:
    - Reads files incrementally rather than loading everything
      into memory.
    - Never modifies or deletes source log files.
    - Provides explicit exceptions for common file errors.
    - Supports configurable encoding and line-size limits.
"""

from __future__ import annotations

import gzip

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence


# ---------------------------------------------------------
# CUSTOM EXCEPTIONS
# ---------------------------------------------------------

class LogParserError(Exception):
    """Base exception for log parser errors."""


class LogFileNotFoundError(LogParserError):
    """Raised when the requested log file does not exist."""


class LogFilePermissionError(LogParserError):
    """Raised when the application cannot access a log file."""


class LogFileFormatError(LogParserError):
    """Raised when a log file cannot be read or decoded."""


class LogFileTooLargeError(LogParserError):
    """Raised when a log file exceeds the configured size limit."""


class LogLineTooLongError(LogParserError):
    """Raised when an individual log entry exceeds the line limit."""


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

@dataclass(frozen=True)
class LogParserConfig:
    """
    Configuration for authentication log parsing.

    Attributes:
        encoding:
            Text encoding used to read log files.

        errors:
            Decoding error strategy. Defaults to replacement
            characters rather than failing on invalid bytes.

        max_line_length:
            Maximum permitted characters in one log entry.

        max_file_size_bytes:
            Optional maximum permitted file size.
            None means no file-size restriction.

        skip_blank_lines:
            Whether empty log entries should be ignored.
    """

    encoding: str = "utf-8"
    errors: str = "replace"
    max_line_length: int = 65536
    max_file_size_bytes: int | None = None
    skip_blank_lines: bool = True

    def __post_init__(self) -> None:

        if not self.encoding:
            raise ValueError("Encoding cannot be empty.")

        if self.errors not in {
            "strict",
            "ignore",
            "replace",
            "surrogateescape",
            "backslashreplace",
        }:
            raise ValueError("Unsupported decoding error strategy.")

        if (
            isinstance(self.max_line_length, bool)
            or not isinstance(self.max_line_length, int)
            or self.max_line_length < 1
        ):
            raise ValueError(
                "max_line_length must be a positive integer."
            )

        if self.max_file_size_bytes is not None:

            if (
                isinstance(self.max_file_size_bytes, bool)
                or not isinstance(self.max_file_size_bytes, int)
                or self.max_file_size_bytes < 1
            ):
                raise ValueError(
                    "max_file_size_bytes must be a positive integer or None."
                )


# ---------------------------------------------------------
# LOG PARSER
# ---------------------------------------------------------

class LogParser:
    """
    Read authentication logs without modifying their contents.

    Example:

        parser = LogParser()

        for line in parser.iter_log_lines("auth.log"):
            print(line)

    The iterator can also be passed directly to the
    Sentinel AI SSH detection engine.
    """

    def __init__(
        self,
        config: LogParserConfig | None = None,
    ) -> None:

        self.config = config or LogParserConfig()

    # -----------------------------------------------------
    # FILE VALIDATION
    # -----------------------------------------------------

    def _validate_file(self, file_path: str | Path) -> Path:
        """
        Validate the supplied path and return a normalized Path.

        Directories and missing files are rejected.
        """

        if not isinstance(file_path, (str, Path)):
            raise TypeError(
                "file_path must be a string or pathlib.Path."
            )

        if isinstance(file_path, str) and not file_path.strip():
            raise ValueError("file_path cannot be empty.")

        path = Path(file_path).expanduser()

        try:

            if not path.exists():
                raise LogFileNotFoundError(
                    f"Log file does not exist: {path}"
                )

            if not path.is_file():
                raise LogFileFormatError(
                    f"Expected a regular file, received: {path}"
                )

            if self.config.max_file_size_bytes is not None:

                file_size = path.stat().st_size

                if file_size > self.config.max_file_size_bytes:
                    raise LogFileTooLargeError(
                        f"File size {file_size} bytes exceeds "
                        f"the configured limit of "
                        f"{self.config.max_file_size_bytes} bytes."
                    )

        except PermissionError as exc:

            raise LogFilePermissionError(
                f"Permission denied while accessing: {path}"
            ) from exc

        except OSError as exc:

            raise LogParserError(
                f"Unable to inspect log file: {path}"
            ) from exc

        return path

    # -----------------------------------------------------
    # OPEN FILE
    # -----------------------------------------------------

    def _open_file(self, path: Path):
        """
        Open a plain-text or gzip-compressed log file.

        File type is identified using the .gz extension.
        """

        if path.suffix.lower() == ".gz":

            return gzip.open(
                path,
                mode="rt",
                encoding=self.config.encoding,
                errors=self.config.errors,
                newline="",
            )

        return path.open(
            mode="r",
            encoding=self.config.encoding,
            errors=self.config.errors,
            newline="",
        )

    # -----------------------------------------------------
    # STREAM LOG ENTRIES
    # -----------------------------------------------------

    def iter_log_lines(
        self,
        file_path: str | Path,
    ) -> Iterator[str]:
        """
        Yield log entries one at a time.

        Memory usage remains approximately proportional to
        the configured maximum line length, not total file size.

        Blank lines are skipped by default.

        Raises:
            LogFileNotFoundError
            LogFilePermissionError
            LogFileFormatError
            LogFileTooLargeError
            LogLineTooLongError
        """

        path = self._validate_file(file_path)

        try:

            with self._open_file(path) as file:

                line_number = 0

                while True:

                    # Read a bounded amount to avoid loading
                    # an arbitrarily large line into memory.
                    line = file.readline(
                        self.config.max_line_length + 2
                    )

                    if not line:
                        break

                    line_number += 1

                    cleaned_line = line.rstrip("\r\n")

                    if len(cleaned_line) > self.config.max_line_length:

                        raise LogLineTooLongError(
                            f"Log entry at line {line_number} "
                            f"exceeds the maximum permitted "
                            f"length of "
                            f"{self.config.max_line_length} characters."
                        )

                    if (
                        self.config.skip_blank_lines
                        and not cleaned_line.strip()
                    ):
                        continue

                    yield cleaned_line

        except PermissionError as exc:

            raise LogFilePermissionError(
                f"Permission denied while reading: {path}"
            ) from exc

        except UnicodeError as exc:

            raise LogFileFormatError(
                f"Unable to decode log file: {path}"
            ) from exc

        except (gzip.BadGzipFile, EOFError, OSError) as exc:

            raise LogFileFormatError(
                f"Unable to read log file: {path}"
            ) from exc

    # -----------------------------------------------------
    # READ COMPLETE FILE
    # -----------------------------------------------------

    def read_log_file(
        self,
        file_path: str | Path,
    ) -> list[str]:
        """
        Read all log entries into a list.

        Warning:
            This method loads the entire file into memory.
            Use iter_log_lines() for large log files.
        """

        return list(self.iter_log_lines(file_path))

    # -----------------------------------------------------
    # READ MULTIPLE FILES
    # -----------------------------------------------------

    def iter_multiple_files(
        self,
        file_paths: Sequence[str | Path],
    ) -> Iterator[tuple[str, str]]:
        """
        Stream entries from multiple log files.

        Yields:
            (source_file, log_entry)

        Each file is processed independently. An exception
        is raised if a file cannot be read.
        """

        for file_path in file_paths:

            path = self._validate_file(file_path)

            for line in self.iter_log_lines(path):

                yield str(path), line


# ---------------------------------------------------------
# CONVENIENCE FUNCTION
# ---------------------------------------------------------

def iter_log_lines(
    file_path: str | Path,
    config: LogParserConfig | None = None,
) -> Iterator[str]:
    """
    Convenience function for reading a log file.

    Example:

        for line in iter_log_lines("auth.log"):
            print(line)
    """

    parser = LogParser(config=config)

    yield from parser.iter_log_lines(file_path)
