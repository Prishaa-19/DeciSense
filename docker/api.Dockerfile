# DeciSense API (also used for the standalone MCP server).
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY --from=ghcr.io/astral-sh/uv:0.12.23 /uv /usr/local/bin/uv

WORKDIR /app

# Dependencies first, so code changes do not reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra anthropic --extra postgres

COPY src ./src
COPY data/sample ./data/sample
RUN uv sync --frozen --no-dev --extra anthropic --extra postgres

RUN useradd --create-home --uid 10001 decisense && mkdir -p /data && chown decisense /data
USER decisense

ENV PATH="/app/.venv/bin:$PATH" \
    STORAGE_ROOT=/data/objects \
    SAMPLE_DATA_DIR=/app/data/sample \
    LOG_FORMAT=json

# Listens on $PORT when the host sets one (Render does), otherwise 8000.
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=5 \
    CMD python -c "import os,urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:%s/api/v1/health' % os.environ.get('PORT', '8000')).status == 200 else 1)"

CMD ["sh", "-c", "exec uvicorn decisense.api.main:create_app --factory --host 0.0.0.0 --port ${PORT:-8000}"]
