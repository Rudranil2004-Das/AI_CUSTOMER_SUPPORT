"""Quick retrieval check: does each test question pull the right document?

Run:  python eval_retrieval.py
Use the printed scores to choose a good MIN_SCORE (in rag/config.py or the sidebar).
"""
from rag import config
from rag.embeddings import get_pinecone
from rag.retriever import Retriever

# (question, expected source file). Questions marked None should NOT be answerable.
CASES = [
    ("How many days do I have to return an item?", "refund_policy.md"),
    ("When will I get my money back?", "refund_policy.md"),
    ("My package hasn't arrived yet", "shipping_delivery.md"),
    ("Do you ship internationally?", "shipping_delivery.md"),
    ("I forgot my password", "account_help.md"),
    ("How do I delete my account?", "account_help.md"),
    ("My card was charged twice", "payments_billing.md"),
    ("Can I cancel my order after placing it?", "order_cancellation.md"),
    ("How long is the warranty on headphones?", "warranty_repairs.md"),
    ("What's the capital of France?", None),
    ("Can you recommend a good pizza place?", None),
]

retriever = Retriever(get_pinecone())
correct = 0
for question, expected in CASES:
    hits = retriever.search(question, top_k=3, min_score=0.0)
    top = hits[0] if hits else None
    got = top.source if top else None
    score = top.score if top else 0.0
    if expected is None:
        ok = score < config.MIN_SCORE
        label = f"off-topic, top score {score:.2f} (want < {config.MIN_SCORE})"
    else:
        ok = got == expected
        label = f"{got} @ {score:.2f} (want {expected})"
    correct += ok
    print(f"[{'PASS' if ok else 'FAIL'}] {question:<48} {label}")
print(f"\n{correct}/{len(CASES)} passed")
