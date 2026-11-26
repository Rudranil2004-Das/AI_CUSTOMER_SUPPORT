"""Pinecone client + hosted embedding helper."""
from pinecone import Pinecone

from . import config


def get_pinecone() -> Pinecone:
    if not config.PINECONE_API_KEY:
        raise RuntimeError("PINECONE_API_KEY is missing. Add it to your .env file.")
    return Pinecone(api_key=config.PINECONE_API_KEY)


def embed(pc: Pinecone, texts: list[str], input_type: str) -> list[list[float]]:
    """input_type is 'passage' for documents and 'query' for user questions."""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), 90):  # hosted inference caps batch size
        resp = pc.inference.embed(
            model=config.EMBED_MODEL,
            inputs=texts[i : i + 90],
            parameters={"input_type": input_type, "truncate": "END"},
        )
        for item in resp:
            vectors.append(list(item["values"]))
    return vectors
