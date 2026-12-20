"""explain.py: how much each word and word pair of a review pushed the model towards positive or negative.

Where it fits: api.py calls explain() for every review and returns the result with the prediction, so the
front end can draw it. Training (train.py) does not use this module.

For multinomial naive Bayes this explanation is exact, not an approximation. The model's log-odds of positive is

    log-odds = prior log-odds + sum over the terms t of the review of  w_t * LLR_t

    w_t     the TF-IDF weight of term t in this review (what the vectorizer passes to the model)
    LLR_t   the log-likelihood ratio of t: log P(t | positive) - log P(t | negative), learned in training
            (the same quantity as in the explainability section of the notebook)

and the probability of positive is sigmoid(log-odds) = 1 / (1 + e^(-log-odds)), the same number predict_proba gives.
So every term has one contribution w_t * LLR_t, and the contributions add up to the decision.
"""

import numpy as np
from sklearn.pipeline import Pipeline

# How many terms the answer lists one by one; the rest are added up into one number, so the sum stays exact.
TOP_TERMS = 12


def explain(pipeline: Pipeline, text: str) -> dict:
    """Splits the model's log-odds for one review into the prior and one contribution per term."""
    # the two steps of the fitted pipeline, by the names given in train.py
    vectorizer = pipeline.named_steps["tfidf"]
    bayes = pipeline.named_steps["bayes"]

    # feature_log_prob_[c, t] = log P(t | class c), with class 0 = negative and 1 = positive;
    # the difference of the two rows is the log-likelihood ratio of every term of the vocabulary
    log_likelihood_ratio = bayes.feature_log_prob_[1] - bayes.feature_log_prob_[0]
    # class_log_prior_ = log P(class); the difference is the log-odds before reading any word (0 for balanced data)
    prior_log_odds = float(bayes.class_log_prior_[1] - bayes.class_log_prior_[0])

    # transform(raw_documents=[...]) gives one sparse row: only the terms that occur in the review are stored.
    # .indices: their columns in the vocabulary; .data: their TF-IDF weights
    row = vectorizer.transform(raw_documents=[text])
    weights = row.data
    contributions = weights * log_likelihood_ratio[row.indices]
    # get_feature_names_out() lists the vocabulary in column order, so [row.indices] gives the terms of this review
    terms = vectorizer.get_feature_names_out()[row.indices]

    # Sort by the size of the push, largest first; np.argsort sorts ascending, so sort the negative sizes
    order = np.argsort(-np.abs(contributions))
    listed = order[:TOP_TERMS]
    rest = order[TOP_TERMS:]

    # Words and pairs of the review that the vectorizer produces but the model never saw in training:
    # they have no column, so they cannot push the decision. build_analyzer() returns the vectorizer's
    # own splitting into lower-case words and word pairs.
    analyzer = vectorizer.build_analyzer()
    unknown_terms = sorted({term for term in analyzer(text) if term not in vectorizer.vocabulary_})

    log_odds = prior_log_odds + float(contributions.sum())
    return {
        "prior_log_odds": round(number=prior_log_odds, ndigits=4),
        "log_odds": round(number=log_odds, ndigits=4),
        "terms": [
            {
                "term": str(terms[i]),
                "tfidf_weight": round(number=float(weights[i]), ndigits=4),
                "log_likelihood_ratio": round(number=float(log_likelihood_ratio[row.indices[i]]), ndigits=4),
                "contribution": round(number=float(contributions[i]), ndigits=4),
            }
            for i in listed
        ],
        "other_terms_count": len(rest),
        "other_terms_contribution": round(number=float(contributions[rest].sum()), ndigits=4),
        "unknown_terms": unknown_terms[:20],
    }
