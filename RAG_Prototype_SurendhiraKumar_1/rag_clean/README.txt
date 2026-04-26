=====================================================
  RAG Customer Support Assistant
  Author: Surendhira Kumar | IN226096002
  No LangChain. No LangGraph. Pure Python.
=====================================================


WHAT THIS USES
--------------
  openai            - LLM API calls
  chromadb          - Vector database
  pypdf             - PDF reading
  sentence-transformers - Embeddings (runs locally, free)
  reportlab         - PDF generation


INSTALL (works on Python 3.9, 3.10, 3.11, 3.12, 3.13)
-------------------------------------------------------
Open terminal inside this folder and run:

    pip install -r requirements.txt


RUN THE DEMO (no API key needed)
----------------------------------
    python demo.py

This runs 5 test queries and shows which ones get
answered directly and which get escalated to HITL.


USE WITH YOUR OWN PDF
----------------------
1. Put your PDF in this folder
2. Ingest it:
       python main.py --ingest yourfile.pdf
3. Start chatting:
       python main.py
4. Single query:
       python main.py --query "What is your return policy?"


USE WITH OPENAI (better answers)
----------------------------------
Create a file called .env in this folder:

    OPENAI_API_KEY=sk-your-key-here

Then run normally. The system auto-detects the key.


FILES
-----
  demo.py         - Self-contained demo, no API key needed
  main.py         - Interactive chat CLI
  loader.py       - PDF reader and chunker
  vector_store.py - ChromaDB embeddings and search
  llm.py          - OpenAI API caller
  graph.py        - 6-node state machine (replaces LangGraph)
  requirements.txt
