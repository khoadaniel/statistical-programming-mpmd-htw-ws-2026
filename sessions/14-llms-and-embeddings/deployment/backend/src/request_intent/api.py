"""api.py: the back end, a FastAPI application that serves the fine-tuned DistilBERT intent classifier.

Where it fits: it runs in the "backend" container and listens on port 8002 (http://localhost:8002). The front end,
through its nginx proxy, sends it a request as JSON and gets back the intent, the attention weights of every layer
and head, and how much each word matters. It loads the saved model folder once, when the server starts.

Endpoints:
    GET  /health         is the service up?
    POST /predict        {"text": "..."} -> intent, top 5 intents, latencies, tokens, attention weights, word effects
    GET  /docs           interactive documentation (Swagger UI), written by FastAPI from the code below
    GET  /openapi.json   the same documentation as a machine-readable schema

Run it without Docker, from the backend folder:
    uv run uvicorn request_intent.api:app --port 8002 --reload
"""

# asynccontextmanager: turns a function with one "yield" into a start-up / shut-down block for the app
from contextlib import asynccontextmanager

from fastapi import FastAPI

from request_intent.config import MODEL_DIR
from request_intent.explain import explain
from request_intent.model import load_model
from request_intent.schemas import HealthOut, PredictionOut, RequestIn

# A dictionary that holds the loaded model while the server runs (the pattern of the FastAPI documentation, "Lifespan Events")
loaded = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once: the code before `yield` when the server starts, the code after it when the server stops."""
    loaded.update(load_model(model_dir=MODEL_DIR))
    yield
    loaded.clear()


app = FastAPI(
    title="Request intent API",
    description="Classifies a request to a voice assistant into one of 59 intents (fine-tuned DistilBERT) "
    "and returns the attention weights of every layer and head.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get(path="/health", response_model=HealthOut)
def health() -> HealthOut:
    """Answers quickly when the server is up and the model is loaded; used by the Docker health check."""
    return HealthOut(status="ok")


# A plain `def` (not `async def`): FastAPI runs it in a separate thread, so a slow model does not block other requests
@app.post(path="/predict", response_model=PredictionOut)
def predict(request: RequestIn) -> PredictionOut:
    """Predicts the intent of one request and returns what the page needs to show how the model read it."""
    return PredictionOut(**explain(loaded=loaded, text=request.text))
