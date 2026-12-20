# Dockerfile: the recipe for the back-end image (the FastAPI app with the model inside).
# Where it fits: docker-compose.yml builds this image for the service "backend" and publishes it on port 8001 of your laptop.
# It lives in backend/, next to pyproject.toml, because it builds the Python project of this folder (the pattern
# of the uv Docker guide); the build context is backend/, so the paths below start there.
# The front end has its own recipe in frontend/Dockerfile.
# Each instruction creates a layer; Docker reuses an unchanged layer from its cache, so the slow steps come first.

# FROM: the base image to start from. The official Python image, version 3.14.11, "slim" (a small Debian Linux).
FROM python:3.14.11-slim

# COPY --from=<image>: copy files out of another image. Here: the uv program from its official image,
# so that we can install the libraries with uv, exactly as pinned in uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/

# WORKDIR: the folder inside the image where the next instructions run (created if it does not exist)
WORKDIR /app

# ENV: environment variables for the build and for the running container.
#   UV_COMPILE_BYTECODE=1: translate the Python files to bytecode now, so the server starts faster
#   UV_LINK_MODE=copy: copy the library files into the environment (links do not work across Docker layers)
#   UV_PYTHON_DOWNLOADS=0: use the Python of the base image, never download another one
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0

# Step 1, the libraries. Copy only the two dependency files first: as long as they do not change,
# Docker reuses the next (slow) layer, even when the code changes.
COPY pyproject.toml uv.lock ./

# RUN: run a command while building the image.
#   uv sync: create the environment /app/.venv with the libraries of uv.lock
#   --locked: stop with an error if uv.lock does not match pyproject.toml, instead of changing versions
#   --no-install-project: install only the libraries, not our own package yet (its code is not copied yet)
#   --no-dev: skip development tools; the "train" group (pandas, ...) is not installed either, it is never asked for
RUN uv sync --locked --no-install-project --no-dev

# Step 2, our package. Copy the code and install it into the same environment.
#   --no-editable: copy the package into .venv instead of linking to src/, as an installed library would be
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

# Step 3, the model file. It must exist: train the model before building (see README, `train-model`).
COPY models/sentiment_model.joblib ./models/sentiment_model.joblib

# Put the environment's programs (python, uvicorn) first on the PATH, so "uvicorn" below finds the right one.
ENV PATH="/app/.venv/bin:$PATH"

# EXPOSE: documents that the server listens on port 8001 (docker-compose.yml publishes the same port on your laptop)
EXPOSE 8001

# CMD: the command the container runs when it starts.
#   uvicorn movie_review_sentiment.api:app: in the module movie_review_sentiment.api, run the object called app
#   --host 0.0.0.0: accept connections from outside the container (the default 127.0.0.1 would accept only its own)
#   --port 8001: the port to listen on (not 8000, which many other projects use)
CMD ["uvicorn", "movie_review_sentiment.api:app", "--host", "0.0.0.0", "--port", "8001"]
