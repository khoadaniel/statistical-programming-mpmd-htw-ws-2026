"""api.py: the back end, a FastAPI application that serves the sentiment model.

Where it fits: it runs in the "backend" container and listens on port 8001 (http://localhost:8001). Other programs (and the
front end, through its nginx proxy) send it a review as JSON and get the prediction back as JSON.
It loads the model file written by train.py once, when the server starts, and never trains.

Endpoints:
    GET  /health         is the service up?
    POST /predict        {"text": "..."} -> label, probability of positive, threshold, model latency,
                         and the explanation: how much each word and word pair pushed the decision
    GET  /docs           interactive documentation (Swagger UI), written by FastAPI from the code below
    GET  /openapi.json   the same documentation as a machine-readable schema

Run it without Docker, from the backend folder:
    uv run uvicorn movie_review_sentiment.api:app --port 8001 --reload
"""

# time.perf_counter(): a clock for measuring short durations; only the difference between two readings is meaningful
import time

# asynccontextmanager: turns a function with one "yield" into a start-up / shut-down block for the app
from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI

# the shared setting (where the model file is) and the request and response schemas
from movie_review_sentiment.config import MODEL_PATH
from movie_review_sentiment.explain import explain
from movie_review_sentiment.schemas import HealthOut, PredictionOut, ReviewIn

# A dictionary that holds the loaded model while the server runs (the pattern of the FastAPI documentation, "Lifespan Events").
model = {}


# --- Start-up: load the model once ----------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once: the code before `yield` when the server starts, the code after it when the server stops."""
    # joblib.load(filename=...) reads the file that train.py saved: {"pipeline": ..., "threshold": ...}
    saved = joblib.load(filename=MODEL_PATH)
    model["pipeline"] = saved["pipeline"]
    model["threshold"] = saved["threshold"]
    # yield: the server now answers requests, until it is stopped
    yield
    # after the server stops: free the memory
    model.clear()


# The application object. title, description and version appear at the top of /docs.
# lifespan=lifespan connects the start-up block above.
app = FastAPI(
    title="Movie review sentiment API",
    description="Predicts whether a short film review is positive or negative (TF-IDF and naive Bayes).",
    version="1.0.0",
    lifespan=lifespan,
)


# --- Endpoints ---------------------------------------------------------------------------------------------

# @app.get(path=...) registers the function below as the answer to GET requests on that path.
# response_model=HealthOut: the answer is checked against HealthOut and documented with it.
@app.get(path="/health", response_model=HealthOut)
def health() -> HealthOut:
    """Answers quickly when the server is up; used by people and by monitoring tools."""
    return HealthOut(status="ok")


# A plain `def` (not `async def`): FastAPI then runs the function in a separate thread, so a slow model
# does not block other requests.
@app.post(path="/predict", response_model=PredictionOut)
def predict(review: ReviewIn) -> PredictionOut:
    """Predicts the sentiment of one review.

    FastAPI reads the JSON body, checks it against ReviewIn and passes it in as `review`.
    """
    # predict_proba(X=[...]) takes a list of texts and returns one row per text, one column per class
    # (0 = negative, 1 = positive); [0, 1] picks row 0, column 1; .item() turns the NumPy number into a Python float
    # perf_counter() before and after the model: the difference is the model's time, without the network
    started = time.perf_counter()
    probability_positive = model["pipeline"].predict_proba(X=[review.text])[0, 1].item()
    model_latency_ms = (time.perf_counter() - started) * 1000
    # the decision rule of the notebook: positive when the probability reaches the tuned threshold
    label = "positive" if probability_positive >= model["threshold"] else "negative"
    # round(number=..., ndigits=4): four decimals are enough for people to read
    return PredictionOut(
        label=label,
        probability_positive=round(number=probability_positive, ndigits=4),
        threshold=model["threshold"],
        model_latency_ms=round(number=model_latency_ms, ndigits=2),
        # explain(...) splits the same decision into one contribution per term (see explain.py)
        explanation=explain(pipeline=model["pipeline"], text=review.text),
    )
