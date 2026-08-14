"""A local sentence-embedding backend for binsg, via sentence-transformers.

The Rust original (binsg-candle) hand-builds this entire pipeline against
candle's tensor primitives: load config.json/tokenizer.json/model.safetensors,
download them from HuggingFace on first use, run a BERT forward pass, then
mean-pool the per-token outputs weighted by the attention mask (the specific
pooling strategy this model family was fine-tuned to expect). It does all of
that by hand because Rust has no equivalent to Python's sentence-transformers
library.

In Python, sentence-transformers already *is* that pipeline -- including
the download-on-first-use caching (via huggingface_hub under the hood)
and the correct pooling for this exact model family -- so wrapping it is
the idiomatic port here, not reimplementing a BERT forward pass by hand
against raw `transformers` + `torch`. That reimplementation would just
be rebuilding sentence-transformers from scratch for no benefit, the
same way it would be strange to hand-roll HTTP parsing in Python when
`requests` exists.

Requires the `sentence-transformers` package (`pip install
sentence-transformers`), which pulls in `torch` and `transformers`.
"""

from __future__ import annotations

from pathlib import Path

DEFAULT_MODEL_REPO = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    """Loads (downloading on first use, into `model_dir`, if necessary)
    a local sentence-embedding model and implements the TextEmbedder
    protocol against it.
    """

    def __init__(self, model_dir: str | Path = "model", model_repo: str = DEFAULT_MODEL_REPO) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "binsg's embedding backend needs the 'sentence-transformers' package: "
                "pip install sentence-transformers"
            ) from exc

        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

        # cache_folder is what makes this behave like the Rust version's
        # --model-dir: weights land there on first use (printing
        # sentence-transformers' own download progress, the equivalent
        # of the Rust CLI's one-time "fetching..." lines) and are reused,
        # fully offline, on every run after.
        self._model = SentenceTransformer(model_repo, cache_folder=str(model_dir))
        self._dim = self._model.get_sentence_embedding_dimension()

    @classmethod
    def load_or_fetch(cls, model_dir: str | Path = "model", model_repo: str = DEFAULT_MODEL_REPO) -> "Embedder":
        """Entry point ordinary callers (the CLI) should use. Present for
        API parity with the Rust version's Embedder::load_or_fetch --
        here it's just the constructor, since sentence-transformers
        already handles "fetch if missing, otherwise load from cache" in
        one step.
        """
        return cls(model_dir=model_dir, model_repo=model_repo)

    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        vector = self._model.encode(text, convert_to_numpy=True, show_progress_bar=False)
        return vector.tolist()
