"""schemas.py: what a request and a response of the API look like.

Where it fits: api.py uses these classes to check every request, to shape every response, and to write the
documentation at /docs and /openapi.json.
"""

# BaseModel: the base class of a pydantic schema; Field: adds rules, a description and examples to one field
from pydantic import BaseModel, Field

from request_intent.config import MAX_REQUEST_CHARACTERS


class RequestIn(BaseModel):
    """The request body of POST /predict."""

    text: str = Field(
        min_length=1,
        max_length=MAX_REQUEST_CHARACTERS,
        description="One request to a voice assistant, in English, up to 300 characters. "
        "The model reads at most 64 tokens and cuts the rest.",
        examples=["wake me up at seven tomorrow"],
    )


class IntentProbability(BaseModel):
    """One intent and the model's probability for it."""

    intent: str = Field(description="The intent's name in MASSIVE, <scenario>_<action>, for example alarm_set.")
    probability: float = Field(ge=0, le=1, description="The softmax probability of this intent; all 59 add up to 1.")


class Token(BaseModel):
    """One token of the request, as the WordPiece tokenizer cut it."""

    token: str = Field(description="The token; a piece after the first one of a word starts with ##.")
    word_index: int | None = Field(description="Which typed word it belongs to (0 = the first word); null for [CLS] and [SEP].")


class WordEffect(BaseModel):
    """One typed word and how much the predicted intent depends on it."""

    word: str = Field(description="The word as typed, with any punctuation attached to it.")
    word_index: int = Field(ge=0, description="Its position among the typed words, 0 = the first.")
    probability_without: float = Field(ge=0, le=1, description="The probability of the predicted intent for the request without this word.")
    change: float = Field(description="probability_without minus the probability with the word. Below 0: the word supported the prediction.")
    top_intent_without: str = Field(description="The most probable intent for the request without this word.")


class ReversedOrder(BaseModel):
    """The order test: the same words in reverse order, through the same model."""

    text: str = Field(description="The request with its words in reverse order.")
    probability: float = Field(ge=0, le=1, description="The probability of the originally predicted intent for the reversed request.")
    top_intent: str = Field(description="The most probable intent for the reversed request.")
    top_probability: float = Field(ge=0, le=1, description="Its probability.")


class PredictionOut(BaseModel):
    """The response body of POST /predict."""

    intent: str = Field(description="The predicted intent: the one with the highest probability.")
    probability: float = Field(ge=0, le=1, description="Its probability.")
    top_intents: list[IntentProbability] = Field(description="The 5 most probable intents, most probable first.")
    model_latency_ms: float = Field(ge=0, description="Time of one forward pass for this request, in milliseconds.")
    explanation_latency_ms: float = Field(ge=0, description="Time of the extra forward pass: the request without each word, and in reverse order.")
    tokens: list[Token] = Field(description="The tokens the model read, [CLS] first and [SEP] last.")
    is_truncated: bool = Field(description="True when the request had more than 64 tokens and the rest was cut.")
    words: list[WordEffect] = Field(description="Every word the model read, in the order typed.")
    reversed_order: ReversedOrder = Field(description="The same words in reverse order: a bag-of-words model would not see a difference.")
    attention: list[list[list[list[float]]]] = Field(
        description="attention[layer][head][from][to]: how much the token at position `from` attends to the token at "
        "position `to`, in layer 1 to 6 and head 1 to 12 (indices from 0). Every row [layer][head][from] sums to 1."
    )


class HealthOut(BaseModel):
    """The response body of GET /health."""

    status: str = Field(description="Always 'ok' when the server answers and the model is loaded.")
