"""Meaning check: did the rewrite keep what the original says?"""
from __future__ import annotations

from sentence_transformers import SentenceTransformer, util


class MeaningCheck:
    def __init__(self, model_id: str = "sentence-transformers/all-mpnet-base-v2"):
        self.model = SentenceTransformer(model_id)

    def similarity(self, a: str, b: str) -> float:
        ea, eb = self.model.encode([a, b], convert_to_tensor=True, normalize_embeddings=True)
        return float(util.cos_sim(ea, eb))


def length_ratio(original: str, rewrite: str) -> float:
    return len(rewrite.split()) / max(1, len(original.split()))
