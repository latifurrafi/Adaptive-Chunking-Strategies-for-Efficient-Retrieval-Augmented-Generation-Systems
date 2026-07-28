"""Embedding + cohesion signals.

Two tiers, matching the paper's thesis:
  * STEmbedder   -> transformer sentence embeddings (EXPENSIVE; the semantic teacher / dense retriever)
  * tfidf_*      -> TF-IDF cohesion (CHEAP; one of LeanChunk's signals, CPU-only)
"""
import numpy as np


class STEmbedder:
    """Lazy sentence-transformers wrapper (loads the model on first use)."""

    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2", device=None, batch_size=64):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode(self, texts):
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        model = self._load()
        emb = model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,      # cosine == dot product
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(emb, dtype=np.float32)


def consecutive_distances(embeddings):
    """1 - cosine similarity between consecutive (already-normalised) rows."""
    if embeddings is None or len(embeddings) < 2:
        return np.zeros(0, dtype=np.float32)
    sims = np.sum(embeddings[:-1] * embeddings[1:], axis=1)
    return 1.0 - sims


def tfidf_matrix(sentences):
    """L2-normalised TF-IDF rows for a list of sentences (per-document fit)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    if not sentences:
        return None
    try:
        vec = TfidfVectorizer(min_df=1, stop_words="english")
        X = vec.fit_transform(sentences)
        if X.shape[1] == 0:                      # everything was a stop word
            raise ValueError("empty vocab")
    except ValueError:
        vec = TfidfVectorizer(min_df=1)
        X = vec.fit_transform(sentences)
    return X


def tfidf_consecutive_distances(sentences):
    """Cheap cohesion signal: 1 - cosine between consecutive TF-IDF sentence vectors."""
    if len(sentences) < 2:
        return np.zeros(0, dtype=np.float32)
    X = tfidf_matrix(sentences)
    if X is None or X.shape[1] == 0:
        return np.ones(len(sentences) - 1, dtype=np.float32)
    dists = np.empty(len(sentences) - 1, dtype=np.float32)
    for i in range(len(sentences) - 1):
        sims = X[i].multiply(X[i + 1]).sum()     # rows are L2-normalised -> dot = cosine
        dists[i] = 1.0 - float(sims)
    return dists
