FROM python:3.12-slim

# uv installs exactly what uv.lock pins, so the container matches local dev.
COPY --from=ghcr.io/astral-sh/uv:0.12.9 /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependency layer first, so code edits do not reinstall packages.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY backend ./backend
COPY alembic ./alembic
COPY alembic.ini ./
RUN uv sync --frozen --no-dev

# The agents read the NIFTY universe and holiday calendar from data/reference at request time.
# docker compose also mounts ./data over this, but hosts without volumes (Render) need it baked in.
COPY data/reference ./data/reference

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
# Migrate, then serve. $PORT is set by hosts such as Render; locally it falls back to 8000.
# (docker compose overrides this command for the api and worker services.)
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn backend.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
