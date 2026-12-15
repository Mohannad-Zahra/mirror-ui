"""
ISSUE-031: configurable lightweight embedders (CPU only).

get_embedder(spec) with spec = "qwen3-0.6b" | "qwen3-4b" | "qwen3-8b" | "st:<hf-model-id>" | "hash[:dim]".
Default comes from configs.config.RAG_EMBEDDER_DEFAULT (override with env MIRROR_UI_EMBEDDER).
"hash" is a dependency-free hashing embedder for offline smoke runs; it is NOT a quality embedder.
"""

import math
import os
import re
import zlib
from typing import Optional

from configs.config import RAG_EMBEDDER_DEFAULT

_QWEN3 = {"0.6b": "Qwen/Qwen3-Embedding-0.6B", "4b": "Qwen/Qwen3-Embedding-4B", "8b": "Qwen/Qwen3-Embedding-8B"}


class HashEmbedder:
    """Signed hashing of word unigrams and bigrams. Deterministic, no model download."""

    def __init__(self, dim: int = 256):
        self.dim, self.name = dim, f"hash-{dim}"

    def _vec(self, text: str):
        words = [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.findall(r"[a-z0-9]+", text.lower())]
        v = [0.0] * self.dim
        for f in words + [a + "_" + b for a, b in zip(words, words[1:])]:
            h = zlib.crc32(f.encode())
            v[h % self.dim] += 1.0 if (h >> 20) & 1 else -1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    embed_query = embed_documents


class SentenceTransformerEmbedder:
    """Any sentence-transformers model (CPU by default). Loads on first use, not at import."""

    def __init__(self, model_id: str, device: Optional[str] = None):
        self.model_id = model_id
        self.device = device or os.environ.get("MIRROR_UI_EMBEDDER_DEVICE") or "cpu"
        self.name = model_id
        self._m = None

    def _model(self):
        if self._m is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise RuntimeError("pip install sentence-transformers (or use the 'hash' embedder)") from e
            self._m = SentenceTransformer(self.model_id, device=self.device)
        return self._m

    def embed_documents(self, texts):
        return self._model().encode(list(texts), normalize_embeddings=True).tolist()

    def embed_query(self, texts):
        m = self._model()
        kw = {"prompt_name": "query"} if "query" in (getattr(m, "prompts", None) or {}) else {}
        return m.encode(list(texts), normalize_embeddings=True, **kw).tolist()


class Qwen3EmbeddingClient(SentenceTransformerEmbedder):
    """Qwen3-Embedding via sentence-transformers. size: "0.6b" (default), "4b" or "8b"."""

    def __init__(self, size: str = "0.6b", device: Optional[str] = None):
        super().__init__(_QWEN3[size.lower()], device=device)


def get_embedder(spec=None, device: Optional[str] = None):
    spec = (spec or os.environ.get("MIRROR_UI_EMBEDDER") or RAG_EMBEDDER_DEFAULT).strip()
    kind, _, arg = spec.partition(":")
    if kind == "hash":
        return HashEmbedder(int(arg) if arg else 256)
    if kind == "st" and arg:
        return SentenceTransformerEmbedder(arg, device=device)
    if spec.lower().startswith("qwen3-") and spec.lower()[6:] in _QWEN3:
        return Qwen3EmbeddingClient(spec.lower()[6:], device=device)
    raise ValueError(f"unknown embedder {spec!r}; use qwen3-0.6b|qwen3-4b|qwen3-8b|st:<model>|hash[:dim]")
