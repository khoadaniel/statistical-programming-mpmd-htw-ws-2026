# Session 14 · Large language models I: transformer models, embeddings and their applications

> **Guiding question.** How do language models represent and generate text, and what can we use them for?

## 1 · Embeddings: from words to vectors, and what they are good for

[Open notebook](workbooks/01-lecture-embeddings.ipynb)

- What a language model does: a timeline from counting to the Transformer, next-token prediction, a bigram model counted on descriptions, generating text, why counting runs out, and what prediction teaches.
- Tokens and token counts per language, byte-pair encoding, `tiktoken` encodings, embeddings and cosine similarity.
- The Transformer: attention, multi-head attention, the transformer block, the causal mask and cross-attention. The slides also read “Attention Is All You Need” and show the code in PyTorch.
- Architectures: encoder, decoder and encoder–decoder models with one model of each family at work, pre-training and post-training. The slides add modern decoders, mixture of experts and what is public about the largest models.
- The Hugging Face pattern: Hub and model cards, tokeniser → model → outputs, a classification head, `pipeline()`, reproducibility.
- Sentence-embedding models with sentence-transformers: prefixes, input limits, choosing a model.
- Embedding models and language models: the embedding layer inside every model versus an embedding model, and how the two connect in RAG.
- Semantic search across languages, re-ranking and BM25.
- Clustering decisions on embeddings, with a t-SNE map.
- Embedding features versus TF-IDF, and a learning curve.
- Worked example: finding the heading among similar decisions in other languages.

## 2 · Generative models through an API

[Open notebook](workbooks/02-lecture-generative-models.ipynb)

- Next-token prediction, temperature, prompts, chat templates and the chat API.
- Context window, the cost of a run over the validation decisions, and counting the tokens of a chat request.
- Zero-shot and few-shot classification among candidate headings with structured output (`pydantic`, nested schemas, refusals).
- Comparison with a trained model on quality, cost, latency and data protection; worked example: an LLM against the trained classifier on 200 decisions.
- Abstention: routing unsure requests to a customs officer, and an LLM only for the unsure cases.
- Checkpoint 2: TF-IDF plus embeddings against checkpoint 1 with a paired bootstrap, and the post for the class board.

**End-to-end: sentiment classification with embeddings and a language model.** The film reviews of the Session 13 end-to-end notebook on the same split, in the seven steps from the problem to the report: tokens of an embedding model, sentence embeddings and what they add to word counts, a map of the training embeddings, TF-IDF with naive Bayes against logistic regression on small and larger E5 embeddings, each with one fixed setting and chosen by ROC AUC on one validation set (no grid search, cross-validation or threshold tuning, to keep the work simple), test scores at the threshold 0.5 with bootstrap intervals and the paired interval of the difference; then Claude Haiku 5.5 labels test reviews zero-shot with structured output, compared with the chosen model on quality, time and cost.

[Open notebook](workbooks/end-to-end-sentiment-with-embeddings.ipynb)

**End-to-end: fine-tuning DistilBERT to classify requests into intents.** English requests to a voice assistant (MASSIVE), 59 intents with a long tail, in the seven steps from the problem to the report: how to download DistilBERT, a small and fast BERT model, and its tokenizer from the Hugging Face Hub, tokens, padding and the attention mask, how to write the model as one PyTorch class, `IntentClassifier`, whose forward pass runs the encoder and a classification head (the design of Hugging Face's `DistilBertForSequenceClassification`) on the encoder's `[CLS]` vector, logits, softmax and cross-entropy, log loss, accuracy and macro-F1; one split into training, validation and test sets (no cross-validation, to keep the loop simple); a frozen encoder that trains only the head against the fine-tuned model, both trained by the official PyTorch recipe (a `DataLoader` that shuffles and pads each minibatch, the five-line training step, one prediction function) and chosen on the validation set; test scores with bootstrap intervals and the paired interval of the difference. The appendix shows how the model learns the intents (UMAP maps before and after fine-tuning, the loss over the epochs, calibration) and four ablation studies, each opened by a research question: rare intents, the number of labelled examples, the input length, and one language against many (an English model tested on German requests). The bridge to the final challenge.

[Open notebook](workbooks/end-to-end-intent-classification-with-bert.ipynb)

## Team project until the next session

Decide with evidence whether embeddings or a language model improve the model; checkpoint 2 on the class board.

## Setup

- Both notebooks download small models from the Hugging Face Hub on their first run (about 3.5 GB in total, cached in `~/.cache/huggingface/hub`); run them once before class.
- The checkpoint-2 section encodes 64,808 descriptions (a training sample of 50,000 and the 14,808 validation decisions) once, which is slow on a laptop CPU: run it before class; later runs load the vectors from `workbooks/embeddings_cache/` (ignored by git).
- For a real API model in Block 2, set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` (any OpenAI-compatible provider), or `OPENAI_API_KEY`, or run [Ollama](https://ollama.com) with `ollama pull qwen2.5:3b`. Without any of them the notebook uses the small local model `Qwen/Qwen2.5-0.5B-Instruct`. Never write a key into a notebook.
- The end-to-end notebook downloads `intfloat/multilingual-e5-small` and `intfloat/multilingual-e5-base` on its first run. Its step 8 calls the Claude API: copy `workbooks/.env.example` to `workbooks/.env` and paste your key from the [Claude Console](https://platform.claude.com/settings/keys) (a key file made for Session 15 works too). Without a key, the notebook skips step 8 and runs everything else.
- The DistilBERT end-to-end notebook downloads `distilbert/distilbert-base-uncased` (about 0.27 GB) and, in its Appendix C.4, `distilbert/distilbert-base-multilingual-cased` (about 0.54 GB). Fine-tuning uses a graphics processor when PyTorch finds one (Apple `mps` or NVIDIA `cuda`); on a processor only, it runs but slowly. The fine-tuned model is saved to `workbooks/models/` (the whole model as one safetensors state dict, the tokenizer with `save_pretrained`, the settings as JSON), which Git ignores.
- To regenerate the figures: `uv run python sessions/14-llms-and-embeddings/figures/make_figures.py`.

[Extras and downloaded notebook provenance](workbooks/extras/README.md)
