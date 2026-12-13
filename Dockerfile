FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    SCOUT_DATA_DIR=/data \
    PORT=8000

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev

RUN useradd --create-home scout && mkdir -p /data && chown scout /data
USER scout

EXPOSE 8000
CMD ["sh", "-c", "uv run --no-sync uvicorn talent_scout.presentation.web.app:create_app --factory --host 0.0.0.0 --port ${PORT}"]
