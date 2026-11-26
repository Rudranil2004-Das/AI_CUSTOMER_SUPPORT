"""Query Pinecone and return the chunks that are relevant enough to answer from."""
from dataclasses import dataclass

from pinecone import Pinecone

from . import config
from .embeddings import embed


@dataclass
class Hit:
    id: str
    score: float
    text: str
    source: str
    title: str
    section: str


class Retriever:
    def __init__(self, pc: Pinecone):
        self.pc = pc
        self.index = pc.Index(config.INDEX_NAME)

    def search(self, query: str, top_k: int = config.TOP_K, min_score: float = config.MIN_SCORE) -> list[Hit]:
        vector = embed(self.pc, [query], input_type="query")[0]
        res = self.index.query(
            vector=vector,
            top_k=top_k,
            include_metadata=True,
            namespace=config.NAMESPACE,
        )
        hits = []
        for m in res["matches"]:
            if m["score"] < min_score:  # hallucination guard #1: drop weak matches
                continue
            md = m["metadata"]
            hits.append(
                Hit(
                    id=m["id"],
                    score=float(m["score"]),
                    text=md["text"],
                    source=md["source"],
                    title=md["title"],
                    section=md["section"],
                )
            )
        return hits
