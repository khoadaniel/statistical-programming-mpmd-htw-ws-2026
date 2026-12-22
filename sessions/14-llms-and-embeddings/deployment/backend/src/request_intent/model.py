"""model.py: the IntentClassifier of the notebook, and the code that loads the saved folder.

Where it fits: api.py calls load_model() once when the server starts; explain.py runs the loaded model.

The class is the one of the notebook (6.1) with one change. In the notebook, AutoModel.from_pretrained(...)
DOWNLOADS the pretrained DistilBERT weights, and the fine-tuned weights then replace every one of them.
Here we build the same encoder from its configuration, with random weights, and load the fine-tuned weights
straight away: same result, no download, so the container also starts without an internet connection.
"""

# json: reads model_settings.json
import json

# Path: a file path as an object
from pathlib import Path

import torch

# load_file(filename=...) reads a .safetensors file into a dictionary {parameter name: tensor}
from safetensors.torch import load_file

# AutoTokenizer: loads the saved tokenizer; DistilBertConfig and DistilBertModel: the encoder, built without a download
from transformers import AutoTokenizer, DistilBertConfig, DistilBertModel


def distilbert_configuration() -> DistilBertConfig:
    """The configuration of distilbert/distilbert-base-uncased, the encoder the notebook fine-tuned.

    The values are those of its config.json on the Hugging Face Hub. load_state_dict(strict=True) below checks
    them: if one size were wrong, a parameter tensor would not fit and loading would stop with an error.
    """
    return DistilBertConfig(
        vocab_size=30522,              # tokens in the WordPiece vocabulary
        max_position_embeddings=512,   # the longest input DistilBERT can read, in tokens
        n_layers=6,                    # Transformer encoder layers (BERT has 12)
        n_heads=12,                    # attention heads per layer
        dim=768,                       # the hidden size: every token vector has 768 numbers in every layer
        hidden_dim=3072,               # units of the feed-forward network inside each layer
        # attn_implementation="eager": compute attention step by step in Python code. The faster default
        # (scaled dot-product attention, "sdpa") never returns the attention weights; we need them to show them.
        attn_implementation="eager",
    )


class IntentClassifier(torch.nn.Module):
    """DistilBERT encoder plus a classification head: token tensors in, one logit per intent out.

    The same layers and parameter names as the notebook's class, so its saved state dict fits exactly.
    """

    def __init__(self, n_intents: int, head_dropout: float) -> None:
        super().__init__()
        # the encoder, built from its configuration (random weights until load_state_dict replaces them)
        self.encoder = DistilBertModel(config=distilbert_configuration())
        hidden_size = self.encoder.config.dim
        # the head of the notebook: Linear, ReLU, Dropout, Linear (the layer constructors take their sizes by position)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Dropout(p=head_dropout),
            torch.nn.Linear(hidden_size, n_intents),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """The forward pass of the notebook: token tensors in, logits out, shape (requests, intents)."""
        token_vectors = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(token_vectors[:, 0])


def load_model(model_dir: Path) -> dict:
    """Loads the saved folder: returns {"model", "tokenizer", "intent_names", "max_length"}."""
    settings = json.loads(s=(model_dir / "model_settings.json").read_text())
    model = IntentClassifier(n_intents=len(settings["intent_names"]), head_dropout=settings["head_dropout"])
    # strict=True: every saved tensor must have a layer, and every layer a saved tensor
    model.load_state_dict(state_dict=load_file(filename=model_dir / "model.safetensors"), strict=True)
    # eval(): dropout off, so the same request always gives the same answer
    model.eval()
    return {
        "model": model,
        "tokenizer": AutoTokenizer.from_pretrained(pretrained_model_name_or_path=model_dir / "tokenizer"),
        "intent_names": settings["intent_names"],
        "max_length": settings["max_length"],
    }
