"""Chunk the knowledge base, embed it, and upsert into Pinecone.

Run:  python ingest.py            (create/refresh the index)
      python ingest.py --reset    (wipe the namespace first)
"""
import argparse
import time

from pinecone import ServerlessSpec

from rag import config
from rag.chunker import load_chunks
from rag.embeddings import embed, get_pinecone


def ensure_index(pc) -> None:
    existing = [i["name"] for i in pc.list_indexes()]
    if config.INDEX_NAME not in existing:
        print(f"Creating index '{config.INDEX_NAME}' ...")
        pc.create_index(
            name=config.INDEX_NAME,
            dimension=config.EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud=config.CLOUD, region=config.REGION),
        )
    while not pc.describe_index(config.INDEX_NAME).status["ready"]:
        time.sleep(1)


def ingest(reset: bool = False) -> int:
    pc = get_pinecone()
    ensure_index(pc)
    index = pc.Index(config.INDEX_NAME)

    if reset:
        try:
            index.delete(delete_all=True, namespace=config.NAMESPACE)
        except Exception:
            pass  # namespace does not exist yet

    chunks = load_chunks(config.KB_DIR)
    if not chunks:
        raise RuntimeError(f"No .md files found in {config.KB_DIR}")

    vectors = embed(pc, [c.text for c in chunks], input_type="passage")
    records = [
        {
            "id": c.id,
            "values": v,
            "metadata": {"text": c.text, "source": c.source, "title": c.title, "section": c.section},
        }
        for c, v in zip(chunks, vectors)
    ]
    for i in range(0, len(records), 100):
        index.upsert(vectors=records[i : i + 100], namespace=config.NAMESPACE)
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="delete existing vectors first")
    args = parser.parse_args()
    n = ingest(reset=args.reset)
    print(f"Done. Indexed {n} chunks into '{config.INDEX_NAME}' (namespace '{config.NAMESPACE}').")
