"""explain.py: runs one request through the model and returns what the page shows.

Where it fits: api.py calls explain(...) for every POST /predict. It returns four things:

1. The prediction: the probability of every intent, the most probable first.
2. The attention weights: for every layer (6) and every head (12), a table with one row per token: how the
   token splits its attention over all tokens of the request. Every row sums to 1. This is what the
   self-attention formula softmax(q · k / √64) computes inside the model; we only read it out.
3. How much each word matters: the request is run again once without each word (leave one word out),
   and we compare the probability of the predicted intent with and without the word.
4. The order test: the same words in reverse order. Naive Bayes would give exactly the same answer; BERT does not.

Why two measures? In naive Bayes, the pushes of the words add up exactly to the log-odds, so the explanation
is exact. In BERT, the words mix with each other in 6 layers, so no exact split exists. Attention shows how
information moves between tokens; it is not, by itself, a measure of how much a word decides the prediction
(Jain and Wallace, "Attention is not Explanation", NAACL 2019). Leaving a word out measures that directly.
"""

# re: regular expressions; re.finditer finds every match of a pattern in a text
import re

# time.perf_counter(): a clock for measuring short durations
import time

import torch

from request_intent.config import TOP_INTENTS


def word_spans(text: str) -> list[tuple[int, int]]:
    """The words as the user typed them: (start, end) character positions of every run of non-space characters.

    Example: "it's cold, turn it up" -> [(0, 4), (5, 10), (11, 15), (16, 18), (19, 21)], the words
    "it's", "cold,", "turn", "it", "up". The tokenizer cuts "it's" into three tokens (it ' s); the page groups
    them again under the word the user typed.
    """
    # \S+: one or more characters that are not white space
    return [(match.start(), match.end()) for match in re.finditer(pattern=r"\S+", string=text)]


def run_model(loaded: dict, texts: list[str], is_attention_needed: bool) -> tuple[torch.Tensor, tuple | None, dict]:
    """Runs the model on a list of texts: returns the probabilities, the attention weights (or None) and the encoding."""
    tokenizer = loaded["tokenizer"]
    # return_offsets_mapping=True: for every token, its (start, end) characters in the text; (0, 0) for [CLS] and [SEP]
    encoding = tokenizer(text=texts, padding=True, truncation=True, max_length=loaded["max_length"],
                         return_tensors="pt", return_offsets_mapping=True)
    model = loaded["model"]
    # torch.no_grad(): no gradients, because we only predict
    with torch.no_grad():
        # output_attentions=True: the encoder also returns its attention weights, one tensor per layer,
        # each of shape (texts, heads, tokens, tokens)
        encoder_output = model.encoder(input_ids=encoding["input_ids"], attention_mask=encoding["attention_mask"],
                                       output_attentions=is_attention_needed)
        # [:, 0]: the [CLS] vector of every text; the head turns it into 59 logits, softmax into probabilities
        logits = model.head(encoder_output.last_hidden_state[:, 0])
    probabilities = torch.softmax(input=logits, dim=-1)
    return probabilities, encoder_output.attentions if is_attention_needed else None, encoding


def explain(loaded: dict, text: str) -> dict:
    """One request in, everything the page shows out (the fields of PredictionOut in schemas.py)."""
    intent_names = loaded["intent_names"]

    # 1) The prediction, with the attention weights. perf_counter() before and after: the model's time for one request
    started = time.perf_counter()
    probabilities, attentions, encoding = run_model(loaded=loaded, texts=[text], is_attention_needed=True)
    model_latency_ms = (time.perf_counter() - started) * 1000
    probabilities = probabilities[0]
    # torch.topk(input=..., k=5): the 5 largest probabilities and their positions (= label IDs), largest first
    top = torch.topk(input=probabilities, k=TOP_INTENTS)
    intent_id = int(top.indices[0])

    # 2) The tokens, and which typed word each one belongs to
    tokens = loaded["tokenizer"].convert_ids_to_tokens(ids=encoding["input_ids"][0])
    offsets = encoding["offset_mapping"][0].tolist()
    spans = word_spans(text=text)
    token_words = []
    for start, end in offsets:
        if start == end:
            token_words.append(None)   # [CLS] or [SEP]: no characters in the text
        else:
            # the word whose characters contain the token's first character
            token_words.append(next(index for index, (word_start, word_end) in enumerate(spans) if word_start <= start < word_end))
    # torch.stack(tensors=..., dim=0) puts the 6 layer tensors on top of each other: (layers, texts, heads, tokens, tokens);
    # [:, 0] keeps our one text: (layers, heads, tokens, tokens)
    attention = torch.stack(tensors=attentions, dim=0)[:, 0]

    # 3) Leave one word out: the request again without each word the model read (a word cut off by max_length is skipped)
    read_word_indices = sorted({word_index for word_index in token_words if word_index is not None})
    started = time.perf_counter()
    variants = []
    for word_index in read_word_indices:
        start, end = spans[word_index]
        # the text before the word plus the text after it; " ".join(....split()) closes the double space
        variants.append(" ".join((text[:start] + text[end:]).split()))
    # 4) The order test: the same words in reverse order. A bag-of-words model (naive Bayes on word counts) gives
    # exactly the same answer for both, because it only counts words; DistilBERT reads the order (position embeddings)
    reversed_text = " ".join(reversed(text.split()))
    variants.append(reversed_text)
    # all variants in one batch: one forward pass for all of them; the last row is the reversed request
    variant_probabilities, _, _ = run_model(loaded=loaded, texts=variants, is_attention_needed=False)
    reversed_probabilities = variant_probabilities[-1]
    words = []
    if read_word_indices:
        for row, word_index in enumerate(read_word_indices):
            start, end = spans[word_index]
            probability_without = float(variant_probabilities[row, intent_id])
            words.append({
                "word": text[start:end],
                "word_index": word_index,
                "probability_without": round(number=probability_without, ndigits=4),
                "change": round(number=probability_without - float(probabilities[intent_id]), ndigits=4),
                "top_intent_without": intent_names[int(variant_probabilities[row].argmax())],
            })
    explanation_latency_ms = (time.perf_counter() - started) * 1000

    return {
        "intent": intent_names[intent_id],
        "probability": round(number=float(probabilities[intent_id]), ndigits=4),
        "top_intents": [{"intent": intent_names[int(label_id)], "probability": round(number=float(probability), ndigits=4)}
                        for probability, label_id in zip(top.values, top.indices)],
        "model_latency_ms": round(number=model_latency_ms, ndigits=2),
        "explanation_latency_ms": round(number=explanation_latency_ms, ndigits=2),
        "tokens": [{"token": token, "word_index": word_index} for token, word_index in zip(tokens, token_words)],
        "is_truncated": len(read_word_indices) < len(spans),
        "words": words,
        "reversed_order": {
            "text": reversed_text,
            "probability": round(number=float(reversed_probabilities[intent_id]), ndigits=4),
            "top_intent": intent_names[int(reversed_probabilities.argmax())],
            "top_probability": round(number=float(reversed_probabilities.max()), ndigits=4),
        },
        # .round(decimals=4).tolist(): four decimals are enough to draw and to read as percentages; nested Python lists
        "attention": attention.round(decimals=4).tolist(),
    }
