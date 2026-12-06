
import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app


@pytest.fixture
def client():
    app = create_app()

    with TestClient(app) as test_client:
        yield test_client


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["project"] == "Sentinel AI"
    assert response.json()["status"] == "online"


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_application_status(client):
    response = client.get("/api/v1/status")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "operational"
    assert data["events_in_memory"] == 0
    assert data["alerts_in_memory"] == 0
    assert data["knowledge_documents"] == 0
    assert data["anomaly_model_trained"] is False


def test_empty_alert_list(client):
    response = client.get("/api/v1/alerts")

    assert response.status_code == 200
    assert response.json()["count"] == 0
    assert response.json()["alerts"] == []


def test_anomaly_training_without_events(client):
    response = client.post("/api/v1/anomalies/train")

    assert response.status_code == 400


def test_anomaly_detection_before_training(client):
    response = client.post("/api/v1/anomalies/detect")

    assert response.status_code == 409


def test_explain_missing_alert(client):
    response = client.post("/api/v1/alerts/0/explain")

    assert response.status_code == 404


def test_knowledge_search_empty_database(client):
    response = client.post(
        "/api/v1/knowledge/search",
        json={"query": "SSH brute force"},
    )

    assert response.status_code == 200
    assert response.json()["result_count"] == 0


def test_knowledge_search_rejects_empty_query(client):
    response = client.post(
        "/api/v1/knowledge/search",
        json={"query": ""},
    )

    assert response.status_code == 422


def test_knowledge_search_rejects_invalid_top_k(client):
    response = client.post(
        "/api/v1/knowledge/search",
        json={
            "query": "SSH security",
            "top_k": 0,
        },
    )

    assert response.status_code == 422


def test_add_knowledge_document(client):
    response = client.post(
        "/api/v1/knowledge/documents",
        files={
            "file": (
                "ssh_security.md",
                b"# SSH Security\nSSH brute force attacks involve repeated failed logins.",
                "text/markdown",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["source"] == "ssh_security.md"
    assert data["chunks_created"] >= 1
    assert data["total_documents"] == 1


def test_search_after_adding_knowledge_document(client):
    client.post(
        "/api/v1/knowledge/documents",
        files={
            "file": (
                "ssh_security.txt",
                b"SSH brute force attacks involve repeated failed authentication attempts.",
                "text/plain",
            )
        },
    )

    response = client.post(
        "/api/v1/knowledge/search",
        json={
            "query": "SSH brute force authentication",
            "top_k": 3,
        },
    )

    assert response.status_code == 200
    assert response.json()["result_count"] >= 1
    assert response.json()["results"][0]["source"] == "ssh_security.txt"


def test_unsupported_knowledge_document(client):
    response = client.post(
        "/api/v1/knowledge/documents",
        files={
            "file": (
                "malware.exe",
                b"unsupported content",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 415


def test_empty_log_upload(client):
    response = client.post(
        "/api/v1/logs/ingest",
        files={
            "file": (
                "empty.log",
                b"",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400


def test_unsupported_log_upload(client):
    response = client.post(
        "/api/v1/logs/ingest",
        files={
            "file": (
                "document.pdf",
                b"not a log file",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 415


def test_invalid_alert_index(client):
    response = client.post("/api/v1/alerts/999/explain")

    assert response.status_code == 404


def test_knowledge_document_is_searchable_after_upload(client):
    document = (
        b"Network security firewalls inspect incoming and outgoing traffic. "
        b"Firewall rules determine which connections are permitted."
    )

    upload_response = client.post(
        "/api/v1/knowledge/documents",
        files={
            "file": (
                "firewall.md",
                document,
                "text/markdown",
            )
        },
    )

    assert upload_response.status_code == 200

    search_response = client.post(
        "/api/v1/knowledge/search",
        json={
            "query": "firewall network traffic",
            "top_k": 5,
        },
    )

    assert search_response.status_code == 200
    assert search_response.json()["result_count"] > 0
