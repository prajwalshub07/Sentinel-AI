
"""Automated tests for the Sentinel AI log parser."""

import gzip
import tempfile
import unittest

from pathlib import Path

from backend.app.core.log_parser import (
    LogParser,
    LogParserConfig,
    LogFileNotFoundError,
    LogFileFormatError,
    LogFileTooLargeError,
    LogLineTooLongError,
)


class TestLogParser(unittest.TestCase):

    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.test_directory = Path(self.temp_directory.name)

        self.sample_logs = [
            "Dec  7 10:00:00 server sshd[123]: Failed password for root from 192.0.2.10 port 22 ssh2",
            "Dec  7 10:01:00 server sshd[123]: Accepted password for user from 192.0.2.20 port 22 ssh2",
            "Dec  7 10:02:00 server sshd[123]: Failed password for admin from 192.0.2.30 port 22 ssh2",
        ]

        self.log_file = self.test_directory / "auth.log"
        self.log_file.write_text(
            "\n".join(self.sample_logs) + "\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp_directory.cleanup()

    def test_reads_plain_text_log(self):
        parser = LogParser()

        logs = parser.read_log_file(self.log_file)

        self.assertEqual(len(logs), 3)
        self.assertIn("Failed password", logs[0])

    def test_streams_log_entries(self):
        parser = LogParser()

        logs = list(parser.iter_log_lines(self.log_file))

        self.assertEqual(len(logs), 3)

    def test_skips_blank_lines_by_default(self):
        file_path = self.test_directory / "blank.log"

        file_path.write_text(
            "First entry\n\nSecond entry\n",
            encoding="utf-8",
        )

        parser = LogParser()

        logs = parser.read_log_file(file_path)

        self.assertEqual(logs, ["First entry", "Second entry"])

    def test_preserves_blank_lines_when_configured(self):
        file_path = self.test_directory / "blank.log"

        file_path.write_text(
            "First entry\n\nSecond entry\n",
            encoding="utf-8",
        )

        parser = LogParser(
            LogParserConfig(skip_blank_lines=False)
        )

        logs = parser.read_log_file(file_path)

        self.assertEqual(
            logs,
            ["First entry", "", "Second entry"],
        )

    def test_reads_gzip_log(self):
        file_path = self.test_directory / "auth.log.gz"

        with gzip.open(
            file_path,
            "wt",
            encoding="utf-8",
        ) as file:

            file.write("\n".join(self.sample_logs))

        parser = LogParser()

        logs = parser.read_log_file(file_path)

        self.assertEqual(len(logs), 3)

    def test_handles_missing_file(self):
        parser = LogParser()

        with self.assertRaises(LogFileNotFoundError):
            parser.read_log_file(
                self.test_directory / "missing.log"
            )

    def test_rejects_directory(self):
        parser = LogParser()

        with self.assertRaises(LogFileFormatError):
            parser.read_log_file(self.test_directory)

    def test_enforces_file_size_limit(self):
        parser = LogParser(
            LogParserConfig(max_file_size_bytes=10)
        )

        with self.assertRaises(LogFileTooLargeError):
            parser.read_log_file(self.log_file)

    def test_enforces_line_length_limit(self):
        file_path = self.test_directory / "long.log"

        file_path.write_text(
            "A" * 100 + "\n",
            encoding="utf-8",
        )

        parser = LogParser(
            LogParserConfig(max_line_length=20)
        )

        with self.assertRaises(LogLineTooLongError):
            parser.read_log_file(file_path)

    def test_handles_invalid_utf8_bytes(self):
        file_path = self.test_directory / "invalid.log"

        file_path.write_bytes(
            b"Normal log entry\nInvalid byte: \xff\n"
        )

        parser = LogParser()

        logs = parser.read_log_file(file_path)

        self.assertEqual(len(logs), 2)
        self.assertIn("\ufffd", logs[1])

    def test_rejects_invalid_configuration(self):
        with self.assertRaises(ValueError):
            LogParserConfig(max_line_length=0)

        with self.assertRaises(ValueError):
            LogParserConfig(encoding="")

        with self.assertRaises(ValueError):
            LogParserConfig(errors="invalid")

    def test_rejects_invalid_path_type(self):
        parser = LogParser()

        with self.assertRaises(TypeError):
            parser.read_log_file(123)

    def test_reads_multiple_files(self):
        second_file = self.test_directory / "second.log"

        second_file.write_text(
            "Another authentication event\n",
            encoding="utf-8",
        )

        parser = LogParser()

        results = list(
            parser.iter_multiple_files(
                [self.log_file, second_file]
            )
        )

        self.assertEqual(len(results), 4)
        self.assertEqual(results[0][1], self.sample_logs[0])
        self.assertEqual(
            results[-1][1],
            "Another authentication event",
        )

    def test_convenience_iterator(self):
        from backend.app.core.log_parser import iter_log_lines

        logs = list(iter_log_lines(self.log_file))

        self.assertEqual(len(logs), 3)

    def test_does_not_modify_original_file(self):
        original_content = self.log_file.read_bytes()

        parser = LogParser()
        parser.read_log_file(self.log_file)

        self.assertEqual(
            self.log_file.read_bytes(),
            original_content,
        )

    def test_rejects_empty_path(self):
        parser = LogParser()

        with self.assertRaises(ValueError):
            parser.read_log_file("   ")


if __name__ == "__main__":
    unittest.main()
