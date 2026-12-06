
from pathlib import Path

import pytest

from backend.app.ai.knowledge_base import (
    DocumentTooLargeError,
    InvalidDocumentError,
    KnowledgeBase,
    KnowledgeBaseConfig,
    KnowledgeBaseConfigError,
    UnsupportedFileTypeError,
)


@pytest.fixture
def knowledge_base():
    return KnowledgeBase()


@pytest.fixture
def populated_knowledge_base():
    kb = KnowledgeBase()

    kb.add_text(
        """
        SSH brute force attacks involve repeated failed login attempts.
        Attackers may attempt many passwords against a remote SSH service.
        Security monitoring can identify suspicious authentication patterns.
        """,
        source="ssh-security",
        metadata={"category": "authentication"},
    )

    kb.add_text(
        """
        SQL injection is a web application vulnerability.
        It occurs when untrusted input is included in database queries.
        Parameterized queries help prevent SQL injection attacks.
        """,
        source="web-security",
        metadata={"category": "web"},
    )

    kb.add_text(
        """
        Network firewalls inspect traffic entering and leaving a network.
        Firewall policies control which connections are permitted.
        """,
        source="network-security",
        metadata={"category": "network"},
    )

    return kb


# Configuration tests

def test_default_configuration():
    config = KnowledgeBaseConfig()

    assert config.chunk_size == 1000
    assert config.chunk_overlap == 150
    assert config.max_chunks == 10_000
    assert config.min_score == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_size": 50},
        {"chunk_overlap": -1},
        {"chunk_size": 100, "chunk_overlap": 100},
        {"max_file_size_bytes": 0},
        {"max_chunks": 0},
        {"min_score": -0.1},
        {"min_score": 1.1},
        {"min_score": float("nan")},
        {"chunk_size": True},
        {"max_chunks": True},
        {"allowed_extensions": ()},
        {"allowed_extensions": (".txt", "/etc/passwd")},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(KnowledgeBaseConfigError):
        KnowledgeBaseConfig(**kwargs)


def test_invalid_config_type():
    with pytest.raises(KnowledgeBaseConfigError):
        KnowledgeBase(config={})


# Document indexing tests

def test_add_text_creates_document(knowledge_base):
    count = knowledge_base.add_text(
        "SSH authentication security monitoring",
        source="ssh.txt",
    )

    assert count == 1
    assert knowledge_base.document_count == 1
    assert knowledge_base.chunk_count == 1


def test_add_text_rejects_empty_text(knowledge_base):
    with pytest.raises(InvalidDocumentError):
        knowledge_base.add_text("", source="empty.txt")


def test_add_text_rejects_non_string_text(knowledge_base):
    with pytest.raises(InvalidDocumentError):
        knowledge_base.add_text(None, source="invalid.txt")


def test_add_text_rejects_empty_source(knowledge_base):
    with pytest.raises(InvalidDocumentError):
        knowledge_base.add_text("Some text", source=" ")


def test_add_text_rejects_invalid_metadata(knowledge_base):
    with pytest.raises(InvalidDocumentError):
        knowledge_base.add_text(
            "Some text",
            source="invalid",
            metadata={"invalid": object()},
        )


def test_add_text_copies_metadata(knowledge_base):
    metadata = {"category": "security"}

    knowledge_base.add_text(
        "Security documentation",
        source="security",
        metadata=metadata,
    )

    metadata["category"] = "changed"

    result = knowledge_base.search("security")[0]

    assert result.metadata["category"] == "security"


def test_add_text_replaces_existing_source(knowledge_base):
    knowledge_base.add_text(
        "Old authentication documentation",
        source="security",
    )

    knowledge_base.add_text(
        "New firewall documentation",
        source="security",
    )

    assert knowledge_base.document_count == 1
    assert knowledge_base.chunk_count == 1
    assert knowledge_base.search("firewall")
    assert not knowledge_base.search("authentication")


def test_chunking_creates_multiple_chunks():
    kb = KnowledgeBase(
        KnowledgeBaseConfig(
            chunk_size=100,
            chunk_overlap=20,
        )
    )

    text = " ".join(
        f"securityword{i}" for i in range(40)
    )

    count = kb.add_text(text, source="long-document")

    assert count > 1
    assert kb.chunk_count == count

    assert all(
        len(result.text) <= 100
        for result in kb.search("securityword", top_k=count)
    )


def test_chunk_ids_are_deterministic():
    first = KnowledgeBase()
    second = KnowledgeBase()

    first.add_text("SSH authentication security", "document")
    second.add_text("SSH authentication security", "document")

    first_id = first.search("SSH")[0].chunk_id
    second_id = second.search("SSH")[0].chunk_id

    assert first_id == second_id


def test_maximum_chunk_limit_is_enforced():
    kb = KnowledgeBase(
        KnowledgeBaseConfig(
            chunk_size=100,
            chunk_overlap=0,
            max_chunks=1,
        )
    )

    kb.add_text("First document", "first")

    with pytest.raises(DocumentTooLargeError):
        kb.add_text(
            " ".join(f"word{i}" for i in range(100)),
            "second",
        )

    assert kb.document_count == 1


# File ingestion tests

def test_add_text_file(knowledge_base, tmp_path):
    file_path = tmp_path / "security.txt"

    file_path.write_text(
        "SSH authentication and brute force detection",
        encoding="utf-8",
    )

    count = knowledge_base.add_file(file_path)

    assert count == 1
    assert knowledge_base.document_count == 1
    assert knowledge_base.search("brute force")


def test_add_markdown_file(knowledge_base, tmp_path):
    file_path = tmp_path / "security.md"

    file_path.write_text(
        "# Network Security\nFirewalls monitor network traffic.",
        encoding="utf-8",
    )

    knowledge_base.add_file(file_path)

    assert knowledge_base.search("firewalls")


def test_unsupported_file_type(knowledge_base, tmp_path):
    file_path = tmp_path / "malware.exe"
    file_path.write_bytes(b"not a supported document")

    with pytest.raises(UnsupportedFileTypeError):
        knowledge_base.add_file(file_path)


def test_missing_file(knowledge_base, tmp_path):
    with pytest.raises(InvalidDocumentError):
        knowledge_base.add_file(tmp_path / "missing.txt")


def test_file_size_limit(knowledge_base, tmp_path):
    kb = KnowledgeBase(
        KnowledgeBaseConfig(max_file_size_bytes=10)
    )

    file_path = tmp_path / "large.txt"
    file_path.write_text("This document is too large.", encoding="utf-8")

    with pytest.raises(DocumentTooLargeError):
        kb.add_file(file_path)


def test_invalid_utf8_file(knowledge_base, tmp_path):
    file_path = tmp_path / "invalid.txt"
    file_path.write_bytes(b"\xff\xfe\xfa")

    with pytest.raises(InvalidDocumentError):
        knowledge_base.add_file(file_path)


def test_add_directory(knowledge_base, tmp_path):
    (tmp_path / "first.txt").write_text(
        "SSH authentication security",
        encoding="utf-8",
    )

    (tmp_path / "second.md").write_text(
        "Firewall network protection",
        encoding="utf-8",
    )

    (tmp_path / "ignored.pdf").write_bytes(b"ignored")

    count = knowledge_base.add_directory(tmp_path)

    assert count == 2
    assert knowledge_base.document_count == 2


def test_add_directory_non_recursive(knowledge_base, tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()

    (tmp_path / "root.txt").write_text(
        "Root security documentation",
        encoding="utf-8",
    )

    (nested / "nested.txt").write_text(
        "Nested security documentation",
        encoding="utf-8",
    )

    knowledge_base.add_directory(
        tmp_path,
        recursive=False,
    )

    assert knowledge_base.document_count == 1


def test_invalid_directory(knowledge_base, tmp_path):
    with pytest.raises(InvalidDocumentError):
        knowledge_base.add_directory(tmp_path / "missing")


# Retrieval tests

def test_search_returns_relevant_document(populated_knowledge_base):
    results = populated_knowledge_base.search(
        "SSH brute force failed login attempts"
    )

    assert results
    assert results[0].source == "ssh-security"


def test_search_returns_similarity_scores(populated_knowledge_base):
    results = populated_knowledge_base.search("SQL injection")

    assert results
    assert 0.0 <= results[0].score <= 1.0


def test_search_respects_top_k(populated_knowledge_base):
    results = populated_knowledge_base.search(
        "security",
        top_k=2,
    )

    assert len(results) <= 2


def test_search_results_are_sorted(populated_knowledge_base):
    results = populated_knowledge_base.search(
        "security",
        top_k=3,
    )

    scores = [result.score for result in results]

    assert scores == sorted(scores, reverse=True)


def test_search_respects_minimum_score(populated_knowledge_base):
    results = populated_knowledge_base.search(
        "SSH brute force",
        min_score=0.99,
    )

    assert all(result.score >= 0.99 for result in results)


def test_search_returns_empty_for_unknown_terms(populated_knowledge_base):
    results = populated_knowledge_base.search(
        "xyzqwertyunknownterm"
    )

    assert results == []


def test_search_empty_knowledge_base(knowledge_base):
    assert knowledge_base.search("SSH security") == []


@pytest.mark.parametrize(
    "query",
    [
        "",
        " ",
        None,
    ],
)
def test_search_rejects_invalid_query(knowledge_base, query):
    with pytest.raises(InvalidDocumentError):
        knowledge_base.search(query)


@pytest.mark.parametrize(
    "top_k",
    [
        0,
        -1,
        True,
        1.5,
    ],
)
def test_search_rejects_invalid_top_k(
    populated_knowledge_base,
    top_k,
):
    with pytest.raises(InvalidDocumentError):
        populated_knowledge_base.search("security", top_k=top_k)


@pytest.mark.parametrize(
    "min_score",
    [
        -0.1,
        1.1,
        float("nan"),
        True,
        "invalid",
    ],
)
def test_search_rejects_invalid_min_score(
    populated_knowledge_base,
    min_score,
):
    with pytest.raises(InvalidDocumentError):
        populated_knowledge_base.search(
            "security",
            min_score=min_score,
        )


def test_search_result_contains_metadata(populated_knowledge_base):
    results = populated_knowledge_base.search("SSH brute force")

    assert results
    assert results[0].metadata["category"] == "authentication"


def test_search_result_serialization(populated_knowledge_base):
    result = populated_knowledge_base.search("SQL injection")[0]

    serialized = result.to_dict()

    assert serialized["source"] == "web-security"
    assert isinstance(serialized["score"], float)
    assert "text" in serialized
    assert "metadata" in serialized


def test_search_metadata_is_independent(populated_knowledge_base):
    result = populated_knowledge_base.search("SSH")[0]

    result.metadata["category"] = "modified"

    next_result = populated_knowledge_base.search("SSH")[0]

    assert next_result.metadata["category"] == "authentication"


# Document management tests

def test_remove_existing_source(populated_knowledge_base):
    removed = populated_knowledge_base.remove_source("ssh-security")

    assert removed is True
    assert populated_knowledge_base.document_count == 2
    assert "ssh-security" not in populated_knowledge_base.sources


def test_remove_missing_source(knowledge_base):
    assert knowledge_base.remove_source("missing") is False


def test_remove_source_rebuilds_search_index(populated_knowledge_base):
    populated_knowledge_base.remove_source("ssh-security")

    results = populated_knowledge_base.search("SSH brute force")

    assert not results


def test_clear_removes_all_documents(populated_knowledge_base):
    populated_knowledge_base.clear()

    assert populated_knowledge_base.document_count == 0
    assert populated_knowledge_base.chunk_count == 0
    assert populated_knowledge_base.sources == ()
    assert populated_knowledge_base.search("security") == []


def test_sources_returns_document_sources(populated_knowledge_base):
    assert set(populated_knowledge_base.sources) == {
        "ssh-security",
        "web-security",
        "network-security",
    }
