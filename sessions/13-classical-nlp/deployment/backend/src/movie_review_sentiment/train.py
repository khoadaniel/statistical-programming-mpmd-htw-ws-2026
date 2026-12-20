"""train.py: fit the sentiment model once and save it to models/sentiment_model.joblib.

Where it fits: this is the only step that touches the data. It runs on your laptop, before the
containers are built. The back end (api.py) later loads the saved file and never trains.

It repeats the final choice of the notebook end-to-end-movie-review-sentiment-classification.ipynb, without
any search: the same data, the same cleaning, the same split, TF-IDF with single words and word pairs,
multinomial naive Bayes with alpha = 1, and the decision threshold 0.467 that the notebook tuned for F1.

Run it from the backend folder (pyproject.toml names this command in [project.scripts]):
    uv run --group train train-model
"""

# joblib: saves Python objects (here the fitted pipeline) to a file
import joblib

# pandas: tables of data; "pd" is the usual short name
import pandas as pd

# hf_hub_download: downloads one file from the Hugging Face Hub and keeps a local copy in a cache
from huggingface_hub import hf_hub_download

# the two steps of the model, the tool that chains them, the split and the score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# the shared settings: where the model goes, the threshold, the data set
from movie_review_sentiment.config import (
    DATASET_FILES,
    DATASET_REPO_ID,
    DECISION_THRESHOLD,
    MODEL_PATH,
)


def load_reviews() -> tuple[pd.Series, pd.Series]:
    """Loads the reviews as the notebook does and returns the texts and the labels (1 = positive, 0 = negative)."""
    review_parts = []
    for file_name in DATASET_FILES:
        # repo_id: the data set on the Hub; filename: one of its files; repo_type="dataset": a data set, not a model
        local_path = hf_hub_download(repo_id=DATASET_REPO_ID, filename=file_name, repo_type="dataset")
        # read_parquet(path=...) reads the file into a DataFrame
        review_parts.append(pd.read_parquet(path=local_path))
    # concat stacks the three tables; ignore_index=True numbers the rows 0, 1, 2, ... again
    reviews = pd.concat(objs=review_parts, ignore_index=True)

    # Drop repeated texts, as the notebook does, so that no review is in both the training and the test part.
    # duplicated(keep="first") is True for every text that repeats an earlier one; ~ turns True into False and back
    is_duplicate_text = reviews["text"].duplicated(keep="first")
    reviews = reviews[~is_duplicate_text]
    return reviews["text"], reviews["label"]


def build_pipeline() -> Pipeline:
    """The chosen model: text -> TF-IDF rows -> naive Bayes probabilities."""
    return Pipeline(steps=[
        # ngram_range=(1, 2): single words and word pairs; stop words are kept (the default), as in the notebook
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        # alpha=1.0: the smoothing chosen by the grid search of the notebook
        ("bayes", MultinomialNB(alpha=1.0)),
    ])


def main() -> None:
    """Loads the data, fits the pipeline, checks it against the notebook and saves it with its threshold."""
    X, y = load_reviews()

    # The same split as the notebook. X and y are passed by position: train_test_split accepts any number of
    # tables in these slots, so they have no names. test_size=0.25 keeps a quarter for testing; stratify=y keeps
    # 50 % positive reviews in both parts; random_state=0 makes the shuffle the same as in the notebook.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

    pipeline = build_pipeline()
    # fit learns the vocabulary, the IDF weights and the word probabilities from the training reviews only
    pipeline.fit(X=X_train, y=y_train)

    # A quick check that this is the notebook's model: its test ROC AUC there was 0.8731.
    # predict_proba returns one column per class (0, then 1); [:, 1] is the probability of positive
    probability_test = pipeline.predict_proba(X=X_test)[:, 1]
    test_roc_auc = roc_auc_score(y_true=y_test, y_score=probability_test)
    print(f"{len(X_train)} training reviews; test ROC AUC {test_roc_auc:.4f} (notebook: 0.8731)")

    # Save the pipeline and its threshold together in one file, so that they always travel together.
    # mkdir creates the folder; parents=True also creates missing parent folders; exist_ok=True: no error if it exists
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    # joblib.dump(value=..., filename=...) writes the Python object to the file
    joblib.dump(value={"pipeline": pipeline, "threshold": DECISION_THRESHOLD}, filename=MODEL_PATH)
    print(f"saved {MODEL_PATH}")


# Runs main() when the file is started as a program (python -m movie_review_sentiment.train),
# but not when another module only imports it.
if __name__ == "__main__":
    main()
