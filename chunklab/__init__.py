"""
chunklab — an evaluation harness for adaptive chunking strategies in RAG.

Implements the research plan (Adaptive Chunking for Efficient RAG):
  * a portfolio of chunking strategies (fixed / recursive / sentence / semantic teacher / LeanChunk)
  * BM25 + dense retrieval over chunks
  * quality metrics (Recall@k, nDCG@k, MRR) and cost metrics (time, #chunks, size)

The point of the harness is to score every strategy on one protocol so that the
proposed LeanChunk method can be placed on a quality-vs-cost Pareto frontier.
"""
__version__ = "0.1.0"
