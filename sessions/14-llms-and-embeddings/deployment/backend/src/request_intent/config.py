"""config.py: the settings of the back end, kept in one place.

Where it fits: model.py reads the model folder from MODEL_DIR, schemas.py the longest request from
MAX_REQUEST_CHARACTERS, explain.py the number of intents to list from TOP_INTENTS.
"""

# os.getenv reads an environment variable, a setting given to the program from outside (for example by Docker)
import os

# Path: a file path as an object; Path("a") / "b" joins the parts of a path
from pathlib import Path

# The folder that the notebook saved (step 7, "Save the model") and that you copied into backend/models/.
# It holds three parts: model.safetensors (every parameter), tokenizer/ (the vocabulary) and model_settings.json
# (the intent names in the order of their label IDs, the dropout, the longest input in tokens).
# getenv(key=..., default=...) returns the variable MODEL_DIR if it is set, else the default. The default is relative
# to the folder the program is started from: backend/ on your laptop, /app in the container (see backend/Dockerfile).
MODEL_DIR = Path(os.getenv(key="MODEL_DIR", default="models/distilbert-english-massive-intents"))

# The longest request the API accepts, in characters. The model itself reads at most max_length tokens (64, saved in
# model_settings.json) and cuts the rest; this limit is our own rule, so that one call cannot send a whole book.
# MASSIVE requests are short (the notebook found that 64 tokens hold every training request in full).
MAX_REQUEST_CHARACTERS = 300

# How many intents the answer lists, most probable first. The model always computes all 59 probabilities.
TOP_INTENTS = 5
