"""
graph.py
--------
A plain Python state machine that replaces LangGraph.
Same logic: 6 nodes, conditional routing, HITL escalation.

No LangChain. No LangGraph. Just Python functions + a dict.

Author: Surendhira Kumar | IN226096002
"""

import json
import datetime
import os

from vector_store import search
from llm import ask_llm

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.7"))
ESCALATION_LOG = "./escalation_log.json"


# ──────────────────────────────────────────────
# STATE  (plain dict — same concept as LangGraph TypedDict)
# ──────────────────────────────────────────────

def new_state(query: str) -> dict:
    return {
        "query":          query,
        "intent":         "",
        "context":        [],      # list of hit dicts from vector_store.search()
        "answer":         "",
        "confidence":     0.0,
        "escalated":      False,
        "final_response": "",
    }


# ──────────────────────────────────────────────
# NODE 1 — INPUT
# ──────────────────────────────────────────────

def node_input(state: dict) -> dict:
    query = state["query"].strip()
    q = query.lower()

    if any(w in q for w in ["i want refund", "i am angry", "complaint", "sue", "frustrated", "worst", "angry", "disgusted", "unacceptable"]):
        intent = "complaint"
    elif any(w in q for w in ["how to", "how do", "steps", "process", "procedure", "guide"]):
        intent = "procedural"
    elif any(w in q for w in ["what is", "what are", "define", "explain", "meaning", "describe"]):
        intent = "factual"
    else:
        intent = "general"

    print(f"\n[Node: Input]  Intent → {intent}")
    return {**state, "query": query, "intent": intent}


# ──────────────────────────────────────────────
# NODE 2 — RETRIEVAL
# ──────────────────────────────────────────────

def node_retrieval(state: dict, store: dict) -> dict:
    hits = search(store, state["query"], k=4)
    print(f"[Node: Retrieval]  Found {len(hits)} chunks  |  top score: {hits[0]['score'] if hits else 0}")
    return {**state, "context": hits}


# ──────────────────────────────────────────────
# NODE 3 — PROCESSING  (call the LLM)
# ──────────────────────────────────────────────

def node_processing(state: dict) -> dict:
    answer, confidence = ask_llm(state["query"], state["context"])
    print(f"[Node: Processing]  Confidence → {confidence:.2f}")
    return {**state, "answer": answer, "confidence": confidence}


# ──────────────────────────────────────────────
# NODE 4 — ROUTER  (returns next node name)
# ──────────────────────────────────────────────

def node_router(state: dict) -> str:
    intent     = state["intent"]
    confidence = state["confidence"]
    context    = state["context"]
    query      = state["query"]

    if intent == "complaint":
        print("[Node: Router]  → HITL  (complaint)")
        return "hitl"
    if not context:
        print("[Node: Router]  → HITL  (no context retrieved)")
        return "hitl"
    if confidence < CONFIDENCE_THRESHOLD:
        print(f"[Node: Router]  → HITL  (confidence {confidence:.2f} < {CONFIDENCE_THRESHOLD})")
        return "hitl"
    if len(query) > 300:
        print("[Node: Router]  → HITL  (complex query)")
        return "hitl"

    print(f"[Node: Router]  → OUTPUT  (confidence {confidence:.2f})")
    return "output"


# ──────────────────────────────────────────────
# NODE 5 — HITL
# ──────────────────────────────────────────────

def node_hitl(state: dict) -> dict:
    # Log it
    entry = {
        "timestamp":   datetime.datetime.now().isoformat(),
        "query":       state["query"],
        "intent":      state["intent"],
        "llm_answer":  state["answer"],
        "confidence":  state["confidence"],
        "chunks_found": len(state["context"]),
    }
    logs = []
    if os.path.exists(ESCALATION_LOG):
        try:
            with open(ESCALATION_LOG) as f:
                logs = json.load(f)
        except Exception:
            logs = []
    logs.append(entry)
    with open(ESCALATION_LOG, "w") as f:
        json.dump(logs, f, indent=2)

    print("\n" + "="*55)
    print("[Node: HITL]  Query escalated for human review.")
    print(f"  Query: {state['query']}")
    if state["answer"]:
        print(f"  AI draft (low confidence): {state['answer'][:80]}...")
    print("="*55)

    try:
        human = input("  Human Agent — type response (or Enter for default): ").strip()
    except (EOFError, KeyboardInterrupt):
        human = ""

    if not human:
        human = (
            "Thank you for reaching out. Your query has been escalated "
            "to our support team. A specialist will contact you within 24 hours."
        )

    return {**state, "answer": human, "escalated": True}


# ──────────────────────────────────────────────
# NODE 6 — OUTPUT
# ──────────────────────────────────────────────

def node_output(state: dict) -> dict:
    answer    = state["answer"]
    context   = state["context"]
    escalated = state["escalated"]

    # Add source page citations if not escalated
    if not escalated and context:
        pages = sorted(set(c["page"] for c in context if c["page"] > 0))
        if pages:
            answer += f"\n\n[Source: Page(s) {', '.join(str(p) for p in pages)}]"

    if escalated:
        answer += "\n[Response provided by a human agent]"

    print("[Node: Output]  Response ready.")
    return {**state, "final_response": answer}


# ──────────────────────────────────────────────
# GRAPH RUNNER  (replaces LangGraph's .invoke())
# ──────────────────────────────────────────────

def run_graph(query: str, store: dict) -> dict:
    """
    Execute the full pipeline for one query.
    Returns the final state dict.
    """
    state = new_state(query)

    # Fixed nodes
    state = node_input(state)
    state = node_retrieval(state, store)
    state = node_processing(state)

    # Conditional routing
    route = node_router(state)
    if route == "hitl":
        state = node_hitl(state)

    # Always ends here
    state = node_output(state)
    return state
