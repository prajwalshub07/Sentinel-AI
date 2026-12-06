
from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class KnowledgeBaseError(Exception):
    """Base exception for knowledge base operations."""


class InvalidDocumentError(KnowledgeBaseError):
    """Raised when a document or its metadata is invalid."""


class UnsupportedFileTypeError(KnowledgeBaseError):
    """Raised when a document has an unsupported file extension."""


class DocumentTooLargeError(KnowledgeBaseError):
    """Raised when a document exceeds the configured size limit."""


class KnowledgeBaseConfigError(KnowledgeBaseError):
    """Raised when knowledge base configuration is invalid."""


@dataclass(frozen=True, slots=True)
class KnowledgeBaseConfig:
    chunk_size: int = 1000
    chunk_overlap: int = 150
    max_file_size_bytes: int = 2_000_000
    max_chunks: int = 10_000
    min_score: float = 0.0
    allowed_extensions: tuple[str, ...] = (".txt", ".md")

    def __post_init__(self) -> None:
        if (
            isinstance(self.chunk_size, bool)
            or not isinstance(self.chunk_size, int)
            or self.chunk_size < 100
        ):
            raise KnowledgeBaseConfigError(
                "chunk_size must be an integer of at least 100."
            )

        if (
            isinstance(self.chunk_overlap, bool)
            or not isinstance(self.chunk_overlap, int)
            or self.chunk_overlap < 0
            or self.chunk_overlap >= self.chunk_size
        ):
            raise KnowledgeBaseConfigError(
                "chunk_overlap must be non-negative and smaller than chunk_size."
            )

        if (
            isinstance(self.max_file_size_bytes, bool)
            or not isinstance(self.max_file_size_bytes, int)
            or self.max_file_size_bytes <= 0
        ):
            raise KnowledgeBaseConfigError(
                "max_file_size_bytes must be a positive integer."
            )

        if (
            isinstance(self.max_chunks, bool)
            or not isinstance(self.max_chunks, int)
            or self.max_chunks <= 0
        ):
            raise KnowledgeBaseConfigError(
                "max_chunks must be a positive integer."
            )

        if (
            isinstance(self.min_score, bool)
            or not isinstance(self.min_score, (int, float))
            or not math.isfinite(self.min_score)
            or not 0.0 <= self.min_score <= 1.0
        ):
            raise KnowledgeBaseConfigError(
                "min_score must be a finite number between 0 and 1."
            )

        if not isinstance(self.allowed_extensions, tuple) or not self.allowed_extensions:
            raise KnowledgeBaseConfigError(
                "allowed_extensions must be a non-empty tuple."
            )

        for extension in self.allowed_extensions:
            if (
                not isinstance(extension, str)
                or not extension.startswith(".")
                or len(extension) < 2
                or "/" in extension
                or "\\" in extension
            ):
                raise KnowledgeBaseConfigError(
                    "Each allowed extension must be a valid extension such as '.txt'."
                )


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    chunk_id: str
    source: str
    text: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "text": self.text,
            "chunk_index": self.chunk_index,
            "metadata": deepcopy(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class SearchResult:
    chunk_id: str
    source: str
    text: str
    score: float
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "text": self.text,
            "score": self.score,
            "chunk_index": self.chunk_index,
            "metadata": deepcopy(self.metadata),
        }


class KnowledgeBase:
    """
    Local document retrieval engine using TF-IDF and cosine similarity.

    Supported document formats:
        - .txt
        - .md

    The knowledge base stores document chunks in memory. It does not
    persist its index between application restarts.
    """

    def __init__(
        self,
        config: KnowledgeBaseConfig | None = None,
    ) -> None:
        if config is not None and not isinstance(config, KnowledgeBaseConfig):
            raise KnowledgeBaseConfigError(
                "config must be a KnowledgeBaseConfig instance."
            )

        self.config = config or KnowledgeBaseConfig()
        self._documents: dict[str, list[DocumentChunk]] = {}
        self._chunks: list[DocumentChunk] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None

    @property
    def document_count(self) -> int:
        return len(self._documents)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def sources(self) -> tuple[str, ...]:
        return tuple(self._documents.keys())

    def _validate_source(self, source: str) -> str:
        if not isinstance(source, str) or not source.strip():
            raise InvalidDocumentError(
                "Document source must be a non-empty string."
            )

        return source.strip()

    @staticmethod
    def _validate_metadata(
        metadata: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        if metadata is None:
            return {}

        if not isinstance(metadata, Mapping):
            raise InvalidDocumentError(
                "Document metadata must be a mapping."
            )

        try:
            serialized = json.dumps(
                dict(metadata),
                allow_nan=False,
            )
            copied = json.loads(serialized)
        except (TypeError, ValueError, RecursionError) as exc:
            raise InvalidDocumentError(
                "Metadata must contain valid JSON-compatible values."
            ) from exc

        if not isinstance(copied, dict):
            raise InvalidDocumentError(
                "Document metadata must be a JSON object."
            )

        return copied

    def _split_text(self, text: str) -> list[str]:
        """
        Split text into overlapping chunks.

        Attempts to end chunks at whitespace boundaries while enforcing
        the configured maximum character length.
        """
        normalized = " ".join(text.split())

        if not normalized:
            raise InvalidDocumentError(
                "Document text cannot be empty."
            )

        chunks: list[str] = []
        start = 0
        text_length = len(normalized)
        step = self.config.chunk_size - self.config.chunk_overlap

        while start < text_length:
            end = min(start + self.config.chunk_size, text_length)

            if end < text_length:
                boundary = normalized.rfind(" ", start, end)

                if boundary > start:
                    end = boundary

            chunk = normalized[start:end].strip()

            if chunk:
                chunks.append(chunk)

            if end >= text_length:
                break

            next_start = max(start + 1, end - self.config.chunk_overlap)

            # Ensure forward progress even when whitespace boundaries
            # are unusually close together.
            start = next_start

        return chunks

    @staticmethod
    def _create_chunk_id(
        source: str,
        chunk_index: int,
        text: str,
    ) -> str:
        identity = f"{source}\0{chunk_index}\0{text}"
        return hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()

    def _rebuild_index(self) -> None:
        self._chunks = [
            chunk
            for source_chunks in self._documents.values()
            for chunk in source_chunks
        ]

        if not self._chunks:
            self._vectorizer = None
            self._matrix = None
            return

        vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            sublinear_tf=True,
            dtype="float32",
        )

        try:
            matrix = vectorizer.fit_transform(
                [chunk.text for chunk in self._chunks]
            )
        except ValueError as exc:
            raise InvalidDocumentError(
                "Documents do not contain searchable text."
            ) from exc

        self._vectorizer = vectorizer
        self._matrix = matrix

    def add_text(
        self,
        text: str,
        source: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> int:
        """
        Add or replace a text document.

        Returns the number of chunks created.
        """
        source = self._validate_source(source)

        if not isinstance(text, str):
            raise InvalidDocumentError(
                "Document text must be a string."
            )

        if not text.strip():
            raise InvalidDocumentError(
                "Document text cannot be empty."
            )

        document_metadata = self._validate_metadata(metadata)
        text_chunks = self._split_text(text)

        existing_count = sum(
            len(chunks)
            for existing_source, chunks in self._documents.items()
            if existing_source != source
        )

        if existing_count + len(text_chunks) > self.config.max_chunks:
            raise DocumentTooLargeError(
                "Adding this document would exceed the maximum chunk limit."
            )

        new_chunks = [
            DocumentChunk(
                chunk_id=self._create_chunk_id(
                    source,
                    index,
                    chunk_text,
                ),
                source=source,
                text=chunk_text,
                chunk_index=index,
                metadata=deepcopy(document_metadata),
            )
            for index, chunk_text in enumerate(text_chunks)
        ]

        # Replace the existing source only after all validation succeeds.
        previous = self._documents.get(source)
        self._documents[source] = new_chunks

        try:
            self._rebuild_index()
        except Exception:
            if previous is None:
                self._documents.pop(source, None)
            else:
                self._documents[source] = previous

            self._rebuild_index()
            raise

        return len(new_chunks)

    def add_file(
        self,
        file_path: str | Path,
        metadata: Mapping[str, Any] | None = None,
    ) -> int:
        """Read and index a supported local text or Markdown file."""
        try:
            path = Path(file_path)
        except (TypeError, ValueError) as exc:
            raise InvalidDocumentError(
                "file_path must be a valid path."
            ) from exc

        if path.suffix.lower() not in self.config.allowed_extensions:
            raise UnsupportedFileTypeError(
                f"Unsupported document extension: {path.suffix or '(none)'}"
            )

        try:
            if not path.exists() or not path.is_file():
                raise InvalidDocumentError(
                    f"Document file does not exist or is not a file: {path}"
                )

            if path.stat().st_size > self.config.max_file_size_bytes:
                raise DocumentTooLargeError(
                    "Document exceeds the configured file size limit."
                )

            with path.open("r", encoding="utf-8", errors="strict") as file:
                text = file.read(self.config.max_file_size_bytes + 1)

        except UnicodeDecodeError as exc:
            raise InvalidDocumentError(
                "Document must use valid UTF-8 encoding."
            ) from exc
        except OSError as exc:
            raise InvalidDocumentError(
                f"Unable to read document: {path}"
            ) from exc

        if len(text.encode("utf-8")) > self.config.max_file_size_bytes:
            raise DocumentTooLargeError(
                "Document exceeds the configured file size limit."
            )

        return self.add_text(
            text=text,
            source=str(path.resolve()),
            metadata=metadata,
        )

    def add_directory(
        self,
        directory_path: str | Path,
        recursive: bool = True,
    ) -> int:
        """
        Index supported files in a directory.

        Returns the total number of chunks added.
        """
        try:
            directory = Path(directory_path)
        except (TypeError, ValueError) as exc:
            raise InvalidDocumentError(
                "directory_path must be a valid path."
            ) from exc

        if not isinstance(recursive, bool):
            raise InvalidDocumentError(
                "recursive must be a boolean."
            )

        if not directory.exists() or not directory.is_dir():
            raise InvalidDocumentError(
                "The supplied directory does not exist or is not a directory."
            )

        pattern = "**/*" if recursive else "*"

        files = sorted(
            path
            for path in directory.glob(pattern)
            if path.is_file()
            and path.suffix.lower() in self.config.allowed_extensions
        )

        total_chunks = 0

        for path in files:
            total_chunks += self.add_file(path)

        return total_chunks

    def remove_source(self, source: str) -> bool:
        """Remove a document and rebuild the retrieval index."""
        source = self._validate_source(source)

        if source not in self._documents:
            return False

        previous = self._documents.pop(source)

        try:
            self._rebuild_index()
        except Exception:
            self._documents[source] = previous
            self._rebuild_index()
            raise

        return True

    def clear(self) -> None:
        """Remove every indexed document."""
        self._documents.clear()
        self._chunks.clear()
        self._vectorizer = None
        self._matrix = None

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float | None = None,
    ) -> list[SearchResult]:
        """
        Retrieve the most relevant document chunks.

        Results are ordered by descending cosine similarity.
        Scores range from 0 to 1 and are not confidence probabilities.
        """
        if not isinstance(query, str) or not query.strip():
            raise InvalidDocumentError(
                "Search query must be a non-empty string."
            )

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise InvalidDocumentError(
                "top_k must be a positive integer."
            )

        threshold = (
            self.config.min_score
            if min_score is None
            else min_score
        )

        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not 0.0 <= threshold <= 1.0
        ):
            raise InvalidDocumentError(
                "min_score must be a finite number between 0 and 1."
            )

        if not self._chunks or self._vectorizer is None:
            return []

        query_vector = self._vectorizer.transform([query.strip()])

        if query_vector.nnz == 0:
            return []

        scores = cosine_similarity(
            query_vector,
            self._matrix,
        ).ravel()

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: (-float(scores[index]), index),
        )

        results: list[SearchResult] = []

        for index in ranked_indices:
            score = float(scores[index])

            if score < threshold:
                continue

            chunk = self._chunks[index]

            results.append(
                SearchResult(
                    chunk_id=chunk.chunk_id,
                    source=chunk.source,
                    text=chunk.text,
                    score=score,
                    chunk_index=chunk.chunk_index,
                    metadata=deepcopy(chunk.metadata),
                )
            )

            if len(results) >= top_k:
                break

        return results
