"""
llm.py
------
Calls OpenAI GPT to generate an answer from retrieved context.
No LangChain. Pure openai SDK.

Author: Surendhira Kumar | IN226096002
"""

import os
from openai import OpenAI

_client = None

def get_client() -> OpenAI | None:
    global _client
    if _client is None:
        key = os.getenv("OPENAI_API_KEY", "").strip()
        if not key or key == "your_openai_api_key_here":
            return None
        _client = OpenAI(api_key=key)
    return _client


SYSTEM_PROMPT = """You are a professional customer support assistant.
Answer the user's question using ONLY the information in the context below.
If the context does not contain the answer, reply with exactly: I DON'T KNOW
At the very end of your answer, on its own line, write:
CONFIDENCE: <number between 0.0 and 1.0>
where 1.0 means you are fully confident and 0.0 means not at all."""


def ask_llm(query: str, context_chunks: list[dict]) -> tuple[str, float]:
    """
    Call GPT with the query and retrieved context.
    Returns (answer: str, confidence: float)
    """
    client = get_client()

    # Build context block
    context_text = "\n\n---\n\n".join(
        f"[Page {c['page']}]: {c['text']}" for c in context_chunks
    )

    if client is None:
        # Demo mode — no API key
        return demo_answer(query, context_chunks), 0.8

    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            temperature=0.2,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": f"Context:\n{context_text}\n\nQuestion: {query}"},
            ],
        )
        raw = response.choices[0].message.content.strip()
        return parse_response(raw)

    except Exception as e:
        print(f"[LLM] API error: {e}")
        return "I DON'T KNOW", 0.0


def parse_response(raw: str) -> tuple[str, float]:
    """Split LLM output into answer + confidence score."""
    confidence = 0.5
    answer = raw

    if "CONFIDENCE:" in raw:
        parts = raw.rsplit("CONFIDENCE:", 1)
        answer = parts[0].strip()
        try:
            confidence = float(parts[1].strip().split()[0])
            confidence = max(0.0, min(1.0, confidence))
        except (ValueError, IndexError):
            confidence = 0.5

    if "I DON'T KNOW" in answer.upper():
        confidence = min(confidence, 0.1)

    return answer, confidence


def demo_answer(query: str, chunks: list[dict]) -> str:
    """Fallback answer used when no API key is set (demo mode)."""
    if not chunks:
        return "I DON'T KNOW"
    # Return a snippet of the top chunk as a mock answer
    top = chunks[0]["text"][:300]
    return f"[DEMO — no API key] Based on the knowledge base: {top}..."
