# CloudGraphSec — container image (API + dashboard share this image)
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System deps (build tools for any wheels that need compiling).
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only torch first (smaller image), then the rest. torch==2.5.1 is
# then already satisfied when requirements.txt is processed. Falls back to the
# default PyPI build if the CPU index is unreachable (restricted networks).
RUN pip install --upgrade pip \
    && (pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
        || pip install torch==2.5.1)

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Generate the reference scenarios at build time if they are not vendored.
RUN python -m cloudgraphsec.simulator.build_scenarios || true

EXPOSE 8000 8501

# Default command runs the API; docker-compose overrides for the dashboard.
CMD ["uvicorn", "cloudgraphsec.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
