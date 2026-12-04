# Ambiente del progetto: Python 3.12 + pacchetti esattamente come in uv.lock.
# Il codice, i dati e i modelli NON stanno nell'immagine: si montano al lancio
# (vedi run_docker.sh e README_SERVER.md).
#
# Build, dalla radice della repo:
#   docker build -t mamendola/cp-recsys:latest .

# uv 0.9.30 con Python 3.12, fissato anche per digest
FROM ghcr.io/astral-sh/uv:0.9.30-python3.12-bookworm-slim@sha256:e5b65587bce7de595f299855d7385fe7fca39b8a74baa261ba1b7147afa78e58

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

# L'ambiente sta in /opt/venv e non in /app/.venv, perché /app è la repo montata dal server
WORKDIR /opt/build
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-cache

WORKDIR /app
