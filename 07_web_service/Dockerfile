# ─────────────────────────────────────────────────────────────────────
# Dockerfile — Multi-stage build for Customer Segmentation API
#
# Stage 1 (builder): Install Python dependencies
# Stage 2 (runtime): Copy only what is needed — smaller final image
#
# Multi-stage rationale:
#   Build tools (gcc, pip) are needed to compile some packages
#   but NOT needed at runtime. Multi-stage keeps the final image
#   lean and reduces attack surface.
#
# Security principles applied:
#   - Non-root user (app:app) — container cannot write to system dirs
#   - Read-only filesystem mounts in production
#   - No secrets baked into image — all via environment variables
#   - Pinned base image version for reproducibility
# ─────────────────────────────────────────────────────────────────────

# ── STAGE 1: Builder ──────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build dependencies (needed only at build time)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for Docker layer caching.
# If requirements.txt doesn't change, pip install is skipped on rebuild.
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt


# ── STAGE 2: Runtime ─────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

# Install only runtime system dependencies (no build tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for security
# Running as root in a container is a security risk.
# This user cannot write to system directories.
RUN groupadd -r app && useradd -r -g app app

# Copy Python packages from builder stage
COPY --from=builder /root/.local /home/app/.local

# Copy application code
COPY . .

# Create directory for model artefacts (mounted as volume in production)
RUN mkdir -p /app/model_registry && chown -R app:app /app

# Switch to non-root user
USER app

# Add local packages to PATH
ENV PATH=/home/app/.local/bin:$PATH

# ── ENVIRONMENT VARIABLES ─────────────────────────────────────────────
# Defaults — all can be overridden at runtime.
# NEVER hardcode secrets here. Use Kubernetes Secrets or Vault.
ENV APP_ENV=prod \
    PORT=8000 \
    WORKERS=4 \
    LOG_LEVEL=INFO \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# ── EXPOSE ────────────────────────────────────────────────────────────
EXPOSE 8000

# ── HEALTH CHECK ─────────────────────────────────────────────────────
# Kubernetes uses this to determine if the container is ready.
# --interval: check every 30 seconds
# --timeout:  fail if no response in 10 seconds
# --retries:  3 failures = unhealthy
# --start-period: grace period for startup (60 seconds)
HEALTHCHECK --interval=30s --timeout=10s --retries=3 --start-period=60s \
    CMD curl -f http://localhost:8000/health || exit 1

# ── ENTRYPOINT ────────────────────────────────────────────────────────
# Use exec form (JSON array) so signals (SIGTERM) are passed directly
# to uvicorn, enabling graceful shutdown.
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port $PORT --workers $WORKERS --log-level $LOG_LEVEL"]
