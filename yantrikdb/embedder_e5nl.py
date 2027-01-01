"""Prefix-gecorrigeerde e5-embedder voor de YantrikDB-standbytest.

De e5-familie vereist ``query: ``/``passage: ``-prefixen (modelkaart);
de plugin-encoder stuurt ruwe tekst. Deze wrapper voegt ze toe en is
alleen bedoeld als test-arm — beslissend t.o.v. de ruwe HF-route.
"""

from sentence_transformers import SentenceTransformer


class E5NLPrefixEmbedder:
    """Embedder met e5-prefixen; dim wordt door de plugin geprobed.

    De modus komt uit ``E5NL_PREFIX_MODE`` (env) zodat het proces
    tussen laden (passage) en recall (query) kan wisselen zonder dat
    de plugin een tweede instantie hoeft aan te maken.
    """

    def __init__(self, model_name: str = "clips/e5-small-trm-nl") -> None:
        import os

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        mode = os.environ.get("E5NL_PREFIX_MODE", "passage").strip().lower()
        self._mode = mode if mode in ("query", "passage") else "passage"
        self.embedding_dim = 384

    def set_mode(self, mode: str) -> None:
        self._mode = mode if mode in ("query", "passage") else "passage"

    def encode(self, text: str) -> list[float]:
        vec = self._model.encode(
            f"{self._mode}: {text}", show_progress_bar=False
        )
        return [float(x) for x in vec]

    def encode_query(self, text: str) -> list[float]:
        vec = self._model.encode(f"query: {text}", show_progress_bar=False)
        return [float(x) for x in vec]

    def encode_passage(self, text: str) -> list[float]:
        vec = self._model.encode(f"passage: {text}", show_progress_bar=False)
        return [float(x) for x in vec]
