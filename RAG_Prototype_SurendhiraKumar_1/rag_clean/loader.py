"""
loader.py
---------
Loads a PDF and splits it into text chunks.
No LangChain. Uses pypdf only.

Author: Surendhira Kumar | IN226096002
"""

import pypdf


def load_pdf(pdf_path: str) -> list[dict]:
    """
    Read every page of a PDF.
    Returns a list of dicts: { 'text': '...', 'page': N }
    """
    pages = []
    with open(pdf_path, "rb") as f:
        reader = pypdf.PdfReader(f)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append({"text": text, "page": i + 1})
    print(f"[Loader] Loaded {len(pages)} pages from '{pdf_path}'")
    return pages


def chunk_pages(pages: list[dict], chunk_size: int = 500, overlap: int = 50) -> list[dict]:
    """
    Split page texts into overlapping chunks.
    Returns list of dicts: { 'text': '...', 'page': N, 'chunk_id': N }
    """
    chunks = []
    chunk_id = 0

    for page in pages:
        text = page["text"].strip()
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": page["page"],
                    "chunk_id": chunk_id,
                })
                chunk_id += 1
            start += chunk_size - overlap  # slide with overlap

    print(f"[Chunker] Created {len(chunks)} chunks")
    return chunks
