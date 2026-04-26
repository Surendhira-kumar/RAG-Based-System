"""
demo.py — Self-contained demo. No API key. No downloads.
Author: Surendhira Kumar | IN226096002
Run: python demo.py
"""
import os, shutil
import vector_store

KNOWLEDGE = """
ShopEase Customer Support Knowledge Base

RETURN POLICY
Customers may return unused products within 30 days of purchase for a full refund.
Items must be in original packaging. To initiate a return visit our website and
navigate to My Orders then Return Item. Refunds are processed within 5-7 business days.
Digital products and perishable goods are not eligible for returns.

WARRANTY INFORMATION
All electronics come with a 1-year manufacturer warranty. The warranty covers
manufacturing defects but does not cover physical damage or water damage.
To claim warranty contact support@shopease.com with your order number and a photo of the defect.

SHIPPING POLICY
Standard shipping takes 5-7 business days and is free on orders above 50 dollars.
Express shipping takes 2-3 business days and costs 9.99 dollars.
International shipping is available to 40 countries and takes 10-15 business days.

PAYMENT METHODS
We accept Visa Mastercard American Express PayPal and UPI.
All transactions are secured with 256-bit SSL encryption.
We do not store card details on our servers.

ACCOUNT AND PASSWORD
To reset your password click Forgot Password on the login page.
Enter your registered email address and you will receive a reset link valid for 24 hours.
If you do not receive the email check your spam folder or contact support.

CANCELLATION POLICY
Orders can be cancelled within 2 hours of placement at no charge.
After 2 hours cancellation is not possible as the order enters fulfillment.
For already shipped orders use the return process after delivery.
"""

DEMO_QUERIES = [
    ("What is the return policy?",              "→ Should answer directly  (factual)"),
    ("How do I reset my password?",             "→ Should answer directly  (procedural)"),
    ("How long does express shipping take?",    "→ Should answer directly  (factual)"),
    ("I am very angry I want to cancel NOW",    "→ Should escalate to HITL (complaint)"),
    ("What is the meaning of the universe?",    "→ Should escalate to HITL (out of scope)"),
]

BANNER = """
╔══════════════════════════════════════════════════════╗
║     RAG Customer Support Assistant  —  DEMO MODE    ║
║     Author : Surendhira Kumar                        ║
║     ID     : IN226096002                             ║
╚══════════════════════════════════════════════════════╝
"""

def chunk_text(text, size=400, overlap=40):
    paragraphs, current = [], []
    for line in text.strip().split("\n"):
        if line.strip() == "":
            if current:
                paragraphs.append(" ".join(current))
                current = []
        else:
            current.append(line.strip())
    if current:
        paragraphs.append(" ".join(current))

    chunks, chunk_id = [], 0
    for i, para in enumerate(paragraphs):
        start = 0
        while start < len(para):
            txt = para[start:start+size].strip()
            if txt:
                chunks.append({"text": txt, "page": i+1, "chunk_id": chunk_id})
                chunk_id += 1
            start += size - overlap
    return chunks

def main():
    print(BANNER)

    # Use a temp store path for demo
    vector_store.STORE_PATH = "./kb_store_demo.json"

    print("[Step 1/3] Building knowledge base ...")
    chunks = chunk_text(KNOWLEDGE)
    print(f"           Created {len(chunks)} chunks")
    store = vector_store.build_index(chunks)

    print("\n[Step 2/3] Initialising workflow ...")
    from graph import run_graph
    print("           Ready (Input → Retrieval → Processing → Router → HITL/Output)")

    print("\n[Step 3/3] Running demo queries ...\n")
    print("=" * 58)

    for query, note in DEMO_QUERIES:
        print(f"\nQUERY   : {query}")
        print(f"EXPECTED: {note}")
        state = run_graph(query, store)
        print(f"ANSWER  : {state['final_response'][:220]}")
        tag = "ESCALATED → Human Agent" if state["escalated"] else "Direct Answer"
        print(f"RESULT  : {tag}  |  Confidence: {state['confidence']:.0%}")
        print("-" * 58)

    print("\nDemo complete! All 5 queries processed successfully.")

    # Cleanup
    for f in ["./kb_store_demo.json", "./escalation_log.json"]:
        if os.path.exists(f):
            os.remove(f)

if __name__ == "__main__":
    main()
