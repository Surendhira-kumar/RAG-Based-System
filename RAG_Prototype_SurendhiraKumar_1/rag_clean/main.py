"""
main.py — Interactive CLI
Author: Surendhira Kumar | IN226096002
"""
import os, sys, argparse
from dotenv import load_dotenv
load_dotenv()

BANNER = """
╔══════════════════════════════════════════════════════╗
║       RAG Customer Support Assistant                 ║
║       Author : Surendhira Kumar | IN226096002        ║
╚══════════════════════════════════════════════════════╝
Type 'quit' to exit  |  'log' to see escalations
"""

def ingest(pdf_path):
    from loader import load_pdf, chunk_pages
    from vector_store import build_index
    pages = load_pdf(pdf_path)
    chunks = chunk_pages(pages)
    build_index(chunks)
    print("Knowledge base ready.")

def print_result(state):
    print("\n" + "─"*55)
    print(state["final_response"])
    if not state["escalated"]:
        print(f"\n[Confidence: {state['confidence']:.0%}]")
    print("─"*55 + "\n")

def show_log():
    import json
    if not os.path.exists("./escalation_log.json"):
        print("No escalations yet.\n"); return
    with open("./escalation_log.json") as f:
        logs = json.load(f)
    print(f"\n{len(logs)} escalation(s):")
    for e in logs[-5:]:
        print(f"  [{e['timestamp'][:19]}] {e['query'][:60]}")
    print()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ingest", metavar="PDF")
    parser.add_argument("--query",  metavar="QUERY")
    args = parser.parse_args()

    if args.ingest:
        ingest(args.ingest)
        print("Run 'python main.py' to start chatting.")
        return

    from vector_store import load_index
    from graph import run_graph
    try:
        store = load_index()
    except FileNotFoundError:
        print("No knowledge base found.\nRun: python main.py --ingest yourfile.pdf\n")
        sys.exit(1)

    if args.query:
        print_result(run_graph(args.query, store)); return

    print(BANNER)
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!"); break
        if not query: continue
        if query.lower() in ("quit","exit"): print("Bye!"); break
        if query.lower() == "log": show_log(); continue
        print_result(run_graph(query, store))

if __name__ == "__main__":
    main()
