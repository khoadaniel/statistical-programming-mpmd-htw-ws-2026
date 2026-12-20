"""config.py: the settings that training and serving share, kept in one place.

Where it fits: train.py writes the model file to MODEL_PATH and api.py reads it from MODEL_PATH.
Because both import the same name, the two can never disagree about where the file is.
"""

# os.getenv reads an environment variable, a setting given to the program from outside (for example by Docker)
import os

# Path: a file path as an object; Path("a") / "b" joins the parts of a path
from pathlib import Path

# Where the model file is. getenv(key=..., default=...) returns the variable MODEL_PATH if it is set, else the default.
# The default is relative to the folder the program is started from: backend/ on your laptop,
# /app in the container (see backend/Dockerfile).
MODEL_PATH = Path(os.getenv(key="MODEL_PATH", default="models/sentiment_model.joblib"))

# The decision threshold chosen in the notebook (tuned for F1 by cross-validation on the training set).
# A review is called positive when its probability of positive is at least this value.
# train.py saves it inside the model file, so the API always uses the threshold that belongs to its model.
DECISION_THRESHOLD = 0.467

# The longest review the API accepts, in characters. TF-IDF with naive Bayes has no context window (a transformer
# such as BERT reads at most 512 tokens): it counts the words of a text of any length. This limit is our own
# rule for the API, so that one request cannot send a whole book; schemas.py applies it and /docs shows it.
MAX_REVIEW_CHARACTERS = 5000

# The data set on the Hugging Face Hub and its three files, as in the notebook.
DATASET_REPO_ID = "cornell-movie-review-data/rotten_tomatoes"
DATASET_FILES = ["train.parquet", "validation.parquet", "test.parquet"]
