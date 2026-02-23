FROM python:3.11-slim

# Keep image logs unbuffered and avoid bytecode files.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Hugging Face Spaces expects web apps to listen on 7860.
ENV PORT=7860 \
    MLFLOW_TRACKING_URI=file:/app/mlruns \
    MLFLOW_EXPERIMENT_NAME=iot_anomaly_iso_optuna \
    MLFLOW_PRIMARY_METRIC=val_pr_auc \
    SELECT_MODEL_FROM_MLFLOW=1

WORKDIR /app

# Minimal system packages required by common ML Python wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies first to maximize Docker layer cache hits.
COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

# Copy project source and optional run artifacts (mlruns/artifacts if present).
COPY . /app

# Expose the service port used by Hugging Face.
EXPOSE 7860

# Liveness check endpoint.
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
  CMD curl -f http://127.0.0.1:${PORT}/_stcore/health || exit 1

# Start Streamlit app.
CMD ["sh", "-c", "streamlit run streamlit_app.py --server.port=${PORT} --server.address=0.0.0.0"]
