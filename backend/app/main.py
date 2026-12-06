
from datetime import datetime, timezone

from fastapi import FastAPI

from backend.app.ai.incident_explainer import (
    IncidentExplainer,
    IncidentExplainerConfig,
)
from backend.app.ai.knowledge_base import KnowledgeBase
from backend.app.api.routes import router
from backend.app.core.log_ingestion import LogIngestionService
from backend.app.ml.anomaly_detector import IsolationForestAnomalyDetector


def create_app() -> FastAPI:
    app = FastAPI(
        title="Sentinel AI",
        description=(
            "AI-Powered Cybersecurity Intelligence Platform "
            "for security log analysis, threat detection, "
            "anomaly detection and incident intelligence."
        ),
        version="1.0.0",
    )

    # Initialize the application services.
    app.state.ingestion_service = LogIngestionService()
    app.state.anomaly_detector = IsolationForestAnomalyDetector()
    app.state.incident_explainer = IncidentExplainer(
        config=IncidentExplainerConfig.from_env()
    )
    app.state.knowledge_base = KnowledgeBase()

    # In-memory application state for the initial integration.
    app.state.events = []
    app.state.alerts = []
    app.state.anomaly_trained = False

    app.include_router(router)

    @app.get("/")
    def root():
        return {
            "project": "Sentinel AI",
            "message": "Cybersecurity Intelligence Platform",
            "status": "online",
            "version": "1.0.0",
        }

    @app.get("/health")
    def health_check():
        return {
            "status": "healthy",
            "application": "Sentinel AI",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    return app


app = create_app()