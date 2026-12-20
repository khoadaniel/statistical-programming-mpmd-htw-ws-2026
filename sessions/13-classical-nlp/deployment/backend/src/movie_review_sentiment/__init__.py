"""movie_review_sentiment: train and serve a sentiment model for movie reviews.

Where it fits: this folder is the Python package of the deployment workspace (the "src layout").
uv installs it into the environment, so its modules are imported by their package name:

    config.py    the settings that training and serving share (where the model file is, the threshold)
    train.py     fits the model once and saves it; run with `uv run --group train train-model`
    schemas.py   what a request and a response of the API look like
    explain.py   splits a prediction into one push per word and word pair (exact for naive Bayes)
    api.py       the FastAPI application that loads the saved model and answers requests

Training and serving are separate modules on purpose: the back-end container imports only
config, schemas and api, so it never needs the training libraries (pandas, the Hub client).
"""
