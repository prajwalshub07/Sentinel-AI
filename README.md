cat > README.md <<'EOF'
# Sentinel AI

AI-Powered Cybersecurity Intelligence Platform

Sentinel AI is a defensive cybersecurity project that combines log
ingestion, rule-based security detection, machine-learning anomaly
detection, AI-assisted incident explanations, and retrieval-based
cybersecurity knowledge search.

## Features

- Linux authentication log ingestion.
- SSH authentication failure detection.
- SSH brute-force detection using configurable thresholds.
- Security event normalization and validation.
- Isolation Forest-based anomaly detection.
- AI-powered incident explanations through an OpenAI-compatible API.
- Local TF-IDF and cosine-similarity knowledge retrieval.
- FastAPI backend and React + TypeScript dashboard.

## Technology Stack

### Backend
- Python
- FastAPI
- Scikit-learn
- Pandas and NumPy
- SQLAlchemy
- SQLite (initial database dependency)

### Frontend
- React
- TypeScript
- Vite
- Recharts

### AI
- OpenAI-compatible Chat Completions API
- Groq-compatible inference endpoint
- TF-IDF-based retrieval

## Project Structure

```text
backend/
  app/
    ai/
    api/
    core/
    database/
    detection/
    ml/
  tests/

frontend/
  src/
    api/
    components/
    pages/
    types/

data/
  sample_logs/
  processed/

docs/
scripts/