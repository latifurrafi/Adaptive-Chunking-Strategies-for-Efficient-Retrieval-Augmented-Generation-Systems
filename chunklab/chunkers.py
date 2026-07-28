"""The chunking portfolio.

Baselines (cheap)          : FixedSize, Recursive, SentenceWindow
Teacher (expensive)        : Semantic (transformer sentence embeddings)
Proposed (cheap, adaptive) : LeanChunk (structural + TF-IDF cohesion; distillation-ready)

Every chunker implements `split_text(text) -> list[str]`; the base class turns that
into `Chunk` objects. Boundary-based chunkers share `group_sentences`.
"""
from dataclasses import dataclass
import numpy as np

from .text import segment, sentences_of, split_paragraphs, split_sentences, ntokens
from . import embedding


@dataclass
class Chunk:
    doc_id: str
    chunk_id: str
    text: str


def group_sentences(sents, break_after, max_tokens):
    """Group sentences into chunks.

    break_after: iterable/set of indices i meaning "force a boundary between
    sentence i and i+1". max_tokens additionally caps chunk size.
    """
    break_after = set(int(i) for i in break_after)
    chunks, cur, cur_tok = [], [], 0
    for i, s in enumerate(sents):
        st = ntokens(s)
        if cur and cur_tok + st > max_tokens:      # size cap -> flush before adding
            chunks.append(" ".join(cur))
            cur, cur_tok = [], 0
        cur.append(s)
        cur_tok += st
        if i in break_after and cur:               # semantic/structural boundary -> flush
            chunks.append(" ".join(cur))
            cur, cur_tok = [], 0
    if cur:
        chunks.append(" ".join(cur))
    return [c for c in chunks if c.strip()]


class BaseChunker:
    name = "base"

    def split_text(self, text: str):
        raise NotImplementedError

    def chunk_docs(self, documents):
        out = []
        for d in documents:
            for i, ct in enumerate(self.split_text(d["text"])):
                if ct.strip():
                    out.append(Chunk(d["doc_id"], f"{d['doc_id']}::c{i}", ct))
        return out


class FixedSizeChunker(BaseChunker):
    """Consecutive fixed-size token windows with overlap (structure-blind, the cost floor)."""

    def __init__(self, max_tokens=256, overlap=32):
        self.max_tokens = max_tokens
        self.overlap = overlap
        self.name = f"fixed({max_tokens}/{overlap})"

    def split_text(self, text):
        toks = (text or "").split()
        if not toks:
            return []
        step = max(1, self.max_tokens - self.overlap)
        return [" ".join(toks[i:i + self.max_tokens]) for i in range(0, len(toks), step)]


class RecursiveChunker(BaseChunker):
    """Greedy pack of paragraphs -> sentences up to max_tokens (structure-light, no overlap)."""

    def __init__(self, max_tokens=256):
        self.max_tokens = max_tokens
        self.name = f"recursive({max_tokens})"

    def split_text(self, text):
        chunks, cur, cur_tok = [], [], 0
        for para in split_paragraphs(text):
            for s in split_sentences(para) or [para]:
                st = ntokens(s)
                if cur and cur_tok + st > self.max_tokens:
                    chunks.append(" ".join(cur))
                    cur, cur_tok = [], 0
                cur.append(s)
                cur_tok += st
        if cur:
            chunks.append(" ".join(cur))
        return [c for c in chunks if c.strip()]


class SentenceWindowChunker(BaseChunker):
    """Fixed number of sentences per chunk with a stride (classic sentence window)."""

    def __init__(self, window=5, stride=5, max_tokens=100000):
        self.window = window
        self.stride = stride
        self.max_tokens = max_tokens
        self.name = f"sentence({window}/{stride})"

    def split_text(self, text):
        sents = sentences_of(text)
        if not sents:
            return []
        step = max(1, self.stride)
        return [" ".join(sents[i:i + self.window]) for i in range(0, len(sents), step)]


class SemanticChunker(BaseChunker):
    """TEACHER: break where consecutive sentence *embedding* distance exceeds a percentile.

    This is the expensive strategy whose quality LeanChunk aims to reproduce cheaply.
    `boundary_labels` exposes its decisions as silver labels for distillation.
    """

    def __init__(self, embedder, threshold_pct=90.0, max_tokens=256):
        self.embedder = embedder
        self.threshold_pct = threshold_pct
        self.max_tokens = max_tokens
        self.name = f"semantic(p{int(threshold_pct)})"

    def boundary_labels(self, sents):
        """bool array of length len(sents)-1: True == teacher places a boundary here."""
        if len(sents) < 2:
            return np.zeros(max(0, len(sents) - 1), dtype=bool)
        emb = self.embedder.encode(sents)
        dists = embedding.consecutive_distances(emb)
        thr = np.percentile(dists, self.threshold_pct)
        return dists > thr

    def split_text(self, text):
        sents = sentences_of(text)
        if not sents:
            return []
        if len(sents) == 1:
            return [sents[0]]
        breaks = np.where(self.boundary_labels(sents))[0]
        return group_sentences(sents, breaks, self.max_tokens)


class LeanChunker(BaseChunker):
    """PROPOSED: cheap boundary detection from structure + TF-IDF cohesion (no transformer).

    Modes:
      * heuristic  (default): boundary if TF-IDF cohesion drops past a percentile OR a
                              structural break (paragraph / heading) occurs.
      * classifier (distilled): a trained model scores each gap; see chunklab.leanmodel.
    """

    def __init__(self, threshold_pct=90.0, max_tokens=256, use_structure=True,
                 classifier=None, clf_threshold=0.5):
        self.threshold_pct = threshold_pct
        self.max_tokens = max_tokens
        self.use_structure = use_structure
        self.classifier = classifier          # optional distilled model (see leanmodel.py)
        self.clf_threshold = clf_threshold
        tag = "clf" if classifier is not None else f"p{int(threshold_pct)}"
        self.name = f"leanchunk({tag}{'+struct' if use_structure else ''})"

    def _heuristic_breaks(self, units, sents):
        dists = embedding.tfidf_consecutive_distances(sents)
        if len(dists) == 0:
            cohesion_break = np.zeros(0, dtype=bool)
        else:
            thr = np.percentile(dists, self.threshold_pct)
            cohesion_break = dists > thr
        breaks = []
        for i in range(len(sents) - 1):
            struct = self.use_structure and (units[i + 1].para_start or units[i + 1].heading)
            if (i < len(cohesion_break) and cohesion_break[i]) or struct:
                breaks.append(i)
        return breaks

    def _classifier_breaks(self, units, sents):
        from .leanmodel import gap_features
        X = gap_features(units, sents)
        if X.shape[0] == 0:
            return []
        proba = self.classifier.predict_proba(X)[:, 1]
        return list(np.where(proba >= self.clf_threshold)[0])

    def split_text(self, text):
        units = segment(text)
        sents = [u.text for u in units]
        if not sents:
            return []
        if len(sents) == 1:
            return [sents[0]]
        if self.classifier is not None:
            breaks = self._classifier_breaks(units, sents)
        else:
            breaks = self._heuristic_breaks(units, sents)
        return group_sentences(sents, breaks, self.max_tokens)


# ------------------------------------------------------------------ registry
def build_chunker(name, embedder=None, max_tokens=256):
    key = name.lower()
    if key == "fixed":
        return FixedSizeChunker(max_tokens=max_tokens, overlap=max(0, max_tokens // 8))
    if key == "recursive":
        return RecursiveChunker(max_tokens=max_tokens)
    if key == "sentence":
        return SentenceWindowChunker(window=5, stride=5)
    if key == "semantic":
        if embedder is None:
            embedder = embedding.STEmbedder()
        return SemanticChunker(embedder, threshold_pct=90.0, max_tokens=max_tokens)
    if key == "leanchunk":
        return LeanChunker(threshold_pct=90.0, max_tokens=max_tokens, use_structure=True)
    raise ValueError(f"unknown chunker: {name}")
