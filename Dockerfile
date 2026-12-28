# syntax=docker/dockerfile:1.7

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS builder
WORKDIR /build

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# Dependencies come from uv.lock, never re-resolved at build time: a rebuild must not
# silently pull newer FastAPI/httpx/pydantic. --locked fails if uv.lock is stale.
COPY pyproject.toml uv.lock README.md ./
RUN pip install --upgrade pip && pip install uv==0.11.21 \
    && uv export --locked --no-dev --no-emit-project -o /build/requirements.lock \
    && pip wheel --require-hashes --wheel-dir /wheels -r /build/requirements.lock
COPY app ./app
COPY scripts ./scripts
RUN pip wheel --no-deps --wheel-dir /wheels .

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS runtime
WORKDIR /app

LABEL org.opencontainers.image.title="orkoprox" \
      org.opencontainers.image.description="OpenAI-compatible, self-hosted LLM gateway" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Debian security updates the upstream python image does not carry yet. Trivy on
# the 2026-12-14 digest still found 9 fixed HIGH CVEs (glibc, openssl, zstd).
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

RUN addgroup --system app && adduser --system --ingroup app app

COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir --no-deps /wheels/* && pip check && rm -rf /wheels

COPY app ./app
# Operational scripts (e.g. the alerter) are included so sidecar containers
# can find them.
COPY scripts ./scripts

USER app
EXPOSE 8091

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8091/health', timeout=2)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8091"]
