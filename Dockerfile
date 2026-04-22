# ── Stage: runtime ────────────────────────────────────────────────────────────
FROM python:3.11-slim

LABEL maintainer="you@example.com"
LABEL description="MLOps rolling-mean signal pipeline"

# Keeps Python from generating .pyc files and enables unbuffered stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first (cached layer unless requirements change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY run.py config.yaml ./

# Data and outputs are mounted at runtime — no data baked into image
# Default command (overridable at `docker run`)
CMD ["python", "run.py", \
     "--input",    "/data/data.csv", \
     "--config",   "/app/config.yaml", \
     "--output",   "/out/metrics.json", \
     "--log-file", "/out/run.log"]
