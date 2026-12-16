"""Evaluate project selection accuracy against RAG/Storage/summaries_db.txt.

Run with:
    .venv/bin/python tests/eval_project_selection.py
"""

from collections import defaultdict
import os
import sys

# Ensure project root is on sys.path when invoked directly as a script
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
from RAG import vectorDB, vectorizer

load_dotenv()

# 20 prompts across the 5 indexed projects (4 per project: explicit, implicit, specific, short)
EVAL_PROMPTS: list[tuple[str, str]] = [
    # Project-Questions
    ("How do I launch the Project-Questions CLI chat from the terminal?", "Project-Questions"),
    ("How does the RAG vector database choose which project to search?", "Project-Questions"),
    ("How are project files split into overlapping chunks and read back from disk?", "Project-Questions"),
    ("question command vectorDB", "Project-Questions"),
    # Multi-Cloud-Storage
    ("How do I add a new IPC call in Multi-Cloud-Storage?", "Multi-Cloud-Storage"),
    ("How does the Electron app spread files across multiple cloud storage accounts?", "Multi-Cloud-Storage"),
    ("Where is the SQLite manifest and AIMD rate limiter implemented?", "Multi-Cloud-Storage"),
    ("rebalance drain placement lowest fill", "Multi-Cloud-Storage"),
    # London_Undeground_Timings
    ("How does London Underground Timings calculate shortest travel times?", "London_Undeground_Timings"),
    ("How is Dijkstra's algorithm used on the tube station graph?", "London_Undeground_Timings"),
    ("Where are nodes.csv and edges.csv loaded for the Leaflet map?", "London_Undeground_Timings"),
    ("CartoDB Dark Matter station markers", "London_Undeground_Timings"),
    # OpenFrontStatsGen
    ("How do I run the OpenFrontStatsGen pipeline to build dashboard.html?", "OpenFrontStatsGen"),
    ("How are winner spawn locations and early build orders collected from recent matches?", "OpenFrontStatsGen"),
    ("How does launchctl run find_spawn.py and generate_stats_view.py every 30 minutes?", "OpenFrontStatsGen"),
    ("spawn heatmap games.csv backfill", "OpenFrontStatsGen"),
    # Local_LLM
    ("What is on the TODO list for Local_LLM?", "Local_LLM"),
    ("Which project is my starting point for building a tokenizer and model runner from scratch?", "Local_LLM"),
    ("Where am I planning to add temperature sampling to a custom local LLM?", "Local_LLM"),
    ("implement tokenizer model runner from scratch", "Local_LLM"),
]


def evaluate():
    summary_db = os.path.expanduser(os.getenv("PROJECT_SUMMARY_DB"))
    if not os.path.exists(summary_db):
        print(f"Summary DB not found at {summary_db}. Run `question` first to index projects.")
        sys.exit(1)

    top1 = 0
    top2 = 0
    mrr = 0.0
    per_project_correct = defaultdict(int)
    per_project_total = defaultdict(int)

    for idx, (prompt, expected) in enumerate(EVAL_PROMPTS, start=1):
        query_embedding = vectorizer.encode_query(prompt)
        ranked = vectorDB.get_similar_chunks(query_embedding, summary_db, top_k=5)
        names = [meta["project_name"] for _, meta in ranked]
        scores = [float(score) for score, _ in ranked]

        rank = names.index(expected) + 1 if expected in names else None
        per_project_total[expected] += 1

        if rank == 1:
            top1 += 1
            per_project_correct[expected] += 1
            status = "PASS"
        else:
            status = "MISS"

        if rank is not None and rank <= 2:
            top2 += 1
        if rank is not None:
            mrr += 1.0 / rank

        margin = (scores[0] - scores[1]) if len(scores) > 1 else 0.0
        top3_str = ", ".join(f"{n} ({s:.3f})" for n, s in zip(names[:3], scores[:3]))
        print(f"[{status}] #{idx:02d} expected={expected} | margin={margin:.3f}")
        print(f"       prompt: {prompt}")
        print(f"       top-3 : {top3_str}")

    total = len(EVAL_PROMPTS)
    print("\n" + "=" * 60)
    print(f"Top-1 Accuracy : {top1}/{total} ({top1 / total:.1%})")
    print(f"Top-2 Recall   : {top2}/{total} ({top2 / total:.1%})")
    print(f"MRR            : {mrr / total:.3f}")
    print("\nPer-project Top-1:")
    for project in sorted(per_project_total):
        c = per_project_correct[project]
        t = per_project_total[project]
        print(f"  {project:28s} {c}/{t} ({c / t:.0%})")


if __name__ == "__main__":
    evaluate()
