
FROM python:3.14.4-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    DIGIT_ARTIFACT_ROOT=/app \
    DIGIT_LOG_LEVEL=INFO

COPY requirements.txt requirements-api.txt ./

RUN python -m pip install --no-cache-dir \
    -r requirements.txt -r requirements-api.txt \
    && python -m pip check

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 \
    --no-create-home appuser

COPY src/ ./src/
COPY api/ ./api/
COPY frontend/ ./frontend/

COPY models/best_model.joblib ./models/
COPY experiments/best_model_info.json ./experiments/
COPY experiments/final_test_metrics.json ./experiments/

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=3).close()"]

CMD ["python", "-m", "uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
