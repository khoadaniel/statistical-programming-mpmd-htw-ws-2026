"""request_intent: serve the fine-tuned DistilBERT intent classifier and show how it reads a request.

Where it fits: this folder is the Python package of the deployment workspace (the "src layout").
uv installs it into the environment, so its modules are imported by their package name:

    config.py    the settings in one place: where the model folder is, the longest request, the ports
    model.py     the IntentClassifier class of the notebook, built without any download, and the loading code
    schemas.py   what a request and a response of the API look like
    explain.py   runs one request and returns the attention weights of every layer and head,
                 and how much each word matters (the request again without that word)
    api.py       the FastAPI application that loads the saved model once and answers requests

There is no training module: fine-tuning DistilBERT needs a GPU for a reasonable time, so the notebook
trains the model and saves it; this package only loads the saved folder.
"""
