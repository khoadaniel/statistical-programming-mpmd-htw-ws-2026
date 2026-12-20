"""schemas.py: what a request and a response of the API look like.

Where it fits: api.py uses these classes three times: to check every request, to shape every
response, and to write the documentation at /docs and /openapi.json. Keeping them in their own
module makes the contract of the API easy to find and to change without touching the endpoints.
"""

# Literal["a", "b"]: a type that allows only these exact values
from typing import Literal

# BaseModel: the base class of a pydantic schema; Field: adds rules, a description and examples to one field
from pydantic import BaseModel, Field

# the longest review the API accepts, shared with the rest of the package
from movie_review_sentiment.config import MAX_REVIEW_CHARACTERS


class ReviewIn(BaseModel):
    """The request body of POST /predict."""

    # text: a string of 1 to MAX_REVIEW_CHARACTERS (5,000) characters; a request without it, with an empty one
    # or with a longer one gets the answer 422
    text: str = Field(
        min_length=1,
        max_length=MAX_REVIEW_CHARACTERS,
        description="One film review in English, up to 5,000 characters. The model has no context window: "
        "it counts every word, however long the text; the limit is a rule of this API.",
        # examples are shown in /docs; this one is a test quote of the notebook
        examples=["a warm , funny and beautifully acted film ."],
    )


class TermContribution(BaseModel):
    """One word or word pair of the review and how much it pushed the decision."""

    term: str = Field(description="A word or a word pair, lower-cased, as the vectorizer sees it.")
    tfidf_weight: float = Field(description="Its TF-IDF weight in this review: what the vectorizer passes to the model.")
    log_likelihood_ratio: float = Field(
        description="log P(term | positive) - log P(term | negative), learned in training. Above 0: a positive word."
    )
    contribution: float = Field(description="tfidf_weight * log_likelihood_ratio: its push on the log-odds.")


class Explanation(BaseModel):
    """The model's log-odds of positive, split into the prior and one contribution per term."""

    prior_log_odds: float = Field(description="The log-odds before reading any word: log P(positive) - log P(negative).")
    log_odds: float = Field(
        description="prior_log_odds plus all contributions. sigmoid(log_odds) = probability_positive."
    )
    terms: list[TermContribution] = Field(description="The terms with the largest pushes, largest first.")
    other_terms_count: int = Field(ge=0, description="How many further terms of the review are not listed.")
    other_terms_contribution: float = Field(description="The sum of their contributions, so that the total stays exact.")
    unknown_terms: list[str] = Field(
        description="Terms of the review that the model never saw in training; they push nothing (at most 20)."
    )


class PredictionOut(BaseModel):
    """The response body of POST /predict."""

    # label: only the two values "positive" or "negative" are allowed
    label: Literal["positive", "negative"] = Field(description="The predicted class.")
    # ge=0, le=1: the value must be greater than or equal to 0 and less than or equal to 1
    probability_positive: float = Field(ge=0, le=1, description="The model's probability that the review is positive.")
    threshold: float = Field(description="The review is called positive when probability_positive is at least this value.")
    # the time the model needed for this one review, in milliseconds, measured inside the back end
    model_latency_ms: float = Field(ge=0, description="Time the model took to predict, in milliseconds (without the network).")
    # the explanation: why the model decided as it did
    explanation: Explanation = Field(description="How each term of the review pushed the decision.")

    # model_config adds settings to the schema; json_schema_extra puts a full example response into /docs.
    # The probability is the notebook's result for the example review above; the latency is an example value.
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "label": "positive",
                    "probability_positive": 0.896,
                    "threshold": 0.467,
                    "model_latency_ms": 0.42,
                    "explanation": {
                        "prior_log_odds": 0.0,
                        "log_odds": 2.1589,
                        "terms": [
                            {"term": "warm", "tfidf_weight": 0.333, "log_likelihood_ratio": 1.42, "contribution": 0.473},
                        ],
                        "other_terms_count": 0,
                        "other_terms_contribution": 0.0,
                        "unknown_terms": [],
                    },
                }
            ],
        }
    }


class HealthOut(BaseModel):
    """The response body of GET /health."""

    status: Literal["ok"] = Field(description="Always 'ok' when the server answers.")
