from typing import List, Tuple
import numpy as np
try:
    from sentence_transformers import SentenceTransformer
except Exception as e:
    raise ImportError("sentence-transformers required: pip install sentence-transformers") from e

_EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")

class VectorMemory:
    def __init__(self):
        self.store = {}

    def embed(self, text: str) -> np.ndarray:
        return _EMBED_MODEL.encode(text, convert_to_numpy=True)

    def add(self, user_id: str, key: str, text: str, metadata: dict = {}):
        vec = self.embed(text).tolist()
        self.store.setdefault(user_id, []).append({"key": key, "text": text, "vec": vec, "meta": metadata})

    def query(self, user_id: str, query_text: str, top_k: int = 3):
        if user_id not in self.store:
            return []
        qv = self.embed(query_text)
        results = []
        for item in self.store[user_id]:
            vec = np.array(item["vec"])
            score = float(np.dot(vec, qv) / (np.linalg.norm(vec) * np.linalg.norm(qv) + 1e-8))
            results.append((item["text"], score))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]
