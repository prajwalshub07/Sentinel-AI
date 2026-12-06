
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from backend.app.ai.incident_explainer import (
    IncidentExplanationError,
    MissingAPIKeyError,
)
from backend.app.ai.knowledge_base import (
    InvalidDocumentError,
    KnowledgeBaseError,
)
from backend.app.core.log_parser import LogParserError
from backend.app.ml.anomaly_detector import (
    AnomalyDetectionError,
    InsufficientTrainingDataError,
    ModelNotFittedError,
)


router = APIRouter(prefix="/api/v1")


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)


async def _save_upload(
    upload: UploadFile,
    allowed_extensions: tuple[str, ...],
    max_size_bytes: int,
) -> tuple[Path, str]:
    """Save an uploaded file temporarily after validating its extension and size."""

    original_name = Path(upload.filename or "").name
    extension = Path(original_name).suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type.",
        )

    temporary_file = tempfile.NamedTemporaryFile(
        prefix="sentinel_upload_",
        suffix=extension,
        delete=False,
    )
    temporary_path = Path(temporary_file.name)
    total_size = 0

    try:
        while True:
            chunk = await upload.read(1024 * 1024)

            if not chunk:
                break

            total_size += len(chunk)

            if total_size > max_size_bytes:
                raise HTTPException(
                    status_code=413,
                    detail="Uploaded file exceeds the permitted size.",
                )

            temporary_file.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        temporary_file.close()
        await upload.close()

        return temporary_path, original_name

    except Exception:
        if not temporary_file.closed:
            temporary_file.close()

        temporary_path.unlink(missing_ok=True)
        await upload.close()
        raise


def _services(request: Request) -> Any:
    return request.app.state


@router.get("/status")
def application_status(request: Request) -> dict[str, Any]:
    state = _services(request)

    return {
        "application": "Sentinel AI",
        "status": "operational",
        "events_in_memory": len(state.events),
        "alerts_in_memory": len(state.alerts),
        "knowledge_documents": state.knowledge_base.document_count,
        "knowledge_chunks": state.knowledge_base.chunk_count,
        "anomaly_model_trained": state.anomaly_trained,
    }


@router.post("/logs/ingest")
async def ingest_logs(
    request: Request,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    state = _services(request)

    temporary_path, original_name = await _save_upload(
        file,
        allowed_extensions=(".log", ".txt", ".gz"),
        max_size_bytes=10_000_000,
    )

    try:
        result = state.ingestion_service.ingest_file(temporary_path)

        state.events.extend(result.events)
        state.alerts.extend(result.alerts)

        # Bound application memory independently of per-file ingestion limits.
        state.events = state.events[-10_000:]
        state.alerts = state.alerts[-1_000:]

        response = result.to_dict()

        # Report the uploaded filename rather than the temporary filesystem path.
        response["source_file"] = original_name

        for event in response.get("events", []):
            metadata = event.get("metadata", {})
            if metadata.get("source_file") == str(temporary_path):
                metadata["source_file"] = original_name

        return {
            "message": "Log file processed successfully.",
            **response,
        }

    except LogParserError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    finally:
        temporary_path.unlink(missing_ok=True)


@router.get("/alerts")
def get_alerts(request: Request) -> dict[str, Any]:
    alerts = request.app.state.alerts

    return {
        "count": len(alerts),
        "alerts": alerts,
    }


@router.post("/alerts/{alert_index}/explain")
def explain_alert(
    alert_index: int,
    request: Request,
) -> dict[str, Any]:
    state = _services(request)

    if alert_index < 0 or alert_index >= len(state.alerts):
        raise HTTPException(
            status_code=404,
            detail="Alert not found.",
        )

    alert = state.alerts[alert_index]

    try:
        explanation = state.incident_explainer.explain(alert)

        return {
            "alert_index": alert_index,
            "explanation": explanation.to_dict(),
        }

    except MissingAPIKeyError as exc:
        raise HTTPException(
            status_code=503,
            detail="AI explanation service is not configured.",
        ) from exc

    except IncidentExplanationError as exc:
        raise HTTPException(
            status_code=502,
            detail="AI explanation service could not process the request.",
        ) from exc


@router.post("/anomalies/train")
def train_anomaly_detector(request: Request) -> dict[str, Any]:
    state = _services(request)

    if not state.events:
        raise HTTPException(
            status_code=400,
            detail="No security events are available for training.",
        )

    try:
        state.anomaly_detector.fit(state.events)
        state.anomaly_trained = True

        return {
            "message": "Anomaly detection model trained successfully.",
            "training_events": len(state.events),
            "model_trained": True,
        }

    except InsufficientTrainingDataError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except AnomalyDetectionError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@router.post("/anomalies/detect")
def detect_anomalies(request: Request) -> dict[str, Any]:
    state = _services(request)

    if not state.anomaly_trained:
        raise HTTPException(
            status_code=409,
            detail="Train the anomaly detection model before running detection.",
        )

    if not state.events:
        return {
            "count": 0,
            "anomalies": [],
        }

    try:
        results = state.anomaly_detector.detect(state.events)

        anomalies = [
            result.to_dict()
            for result in results
            if result.is_anomaly
        ]

        return {
            "events_analyzed": len(results),
            "anomaly_count": len(anomalies),
            "anomalies": anomalies,
        }

    except ModelNotFittedError as exc:
        raise HTTPException(
            status_code=409,
            detail="The anomaly detection model has not been trained.",
        ) from exc

    except AnomalyDetectionError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@router.post("/knowledge/documents")
async def add_knowledge_document(
    request: Request,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    state = _services(request)

    temporary_path, original_name = await _save_upload(
        file,
        allowed_extensions=(".txt", ".md"),
        max_size_bytes=2_000_000,
    )

    try:
        try:
            content = temporary_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=400,
                detail="Knowledge documents must use UTF-8 encoding.",
            ) from exc

        chunks_created = state.knowledge_base.add_text(
            text=content,
            source=original_name,
            metadata={
                "uploaded_filename": original_name,
                "document_type": temporary_path.suffix.lower(),
            },
        )

        return {
            "message": "Knowledge document indexed successfully.",
            "source": original_name,
            "chunks_created": chunks_created,
            "total_documents": state.knowledge_base.document_count,
            "total_chunks": state.knowledge_base.chunk_count,
        }

    except InvalidDocumentError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except KnowledgeBaseError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    finally:
        temporary_path.unlink(missing_ok=True)


@router.post("/knowledge/search")
def search_knowledge(
    payload: KnowledgeSearchRequest,
    request: Request,
) -> dict[str, Any]:
    knowledge_base = request.app.state.knowledge_base

    try:
        results = knowledge_base.search(
            query=payload.query,
            top_k=payload.top_k,
            min_score=payload.min_score,
        )

        return {
            "query": payload.query,
            "result_count": len(results),
            "results": [
                result.to_dict()
                for result in results
            ],
        }

    except InvalidDocumentError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
