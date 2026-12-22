# Dockerfile: the recipe for the back-end image (the FastAPI app with the fine-tuned DistilBERT inside).
# Where it fits: docker-compose.yml builds this image for the service "backend" and publishes it on port 8002 of your laptop.
# The build context is backend/, so the paths below start there. The same pattern as the naive Bayes back end of the
# classical NLP session (the uv Docker guide): libraries first, then our package, then the model.
# Each instruction creates a layer; Docker reuses an unchanged layer from its cache, so the slow steps come first.

# FROM: the official Python image, version 3.14.11, "slim" (a small Debian Linux)
FROM python:3.14.11-slim

# the uv program, copied from its official image
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/

WORKDIR /app

#   UV_COMPILE_BYTECODE=1: translate the Python files to bytecode now, so the server starts faster
#   UV_LINK_MODE=copy: copy the library files into the environment (links do not work across Docker layers)
#   UV_PYTHON_DOWNLOADS=0: use the Python of the base image, never download another one
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0

# Step 1, the libraries: PyTorch (the CPU build, about 0.2 GB to download), transformers, FastAPI.
# The slowest step; Docker reuses it as long as pyproject.toml and uv.lock do not change.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-dev

# Step 2, our package
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

# Step 3, the model folder (about 0.27 GB): copy it from the notebook's folder first (see README, step 1).
# It comes last, so that a new model does not reinstall the libraries.
COPY models/distilbert-english-massive-intents ./models/distilbert-english-massive-intents

ENV PATH="/app/.venv/bin:$PATH"

# EXPOSE: documents that the server listens on port 8002
EXPOSE 8002

# CMD: the command the container runs when it starts.
#   --host 0.0.0.0: accept connections from outside the container (the default 127.0.0.1 would accept only its own)
#   --port 8002: one more than the naive Bayes back end (8001), so both demos can run at the same time
CMD ["uvicorn", "request_intent.api:app", "--host", "0.0.0.0", "--port", "8002"]
