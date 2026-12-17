"""Evaluate consensus project selection against RAG/Storage/project_summary_dbs/.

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


def _format_model_votes(per_model: dict[str, dict]) -> str:
    parts = []
    for model_name, info in per_model.items():
        short_name = model_name.split("/")[-1]
        if info["abstained"]:
            parts.append(f"{short_name}:ABST({info['top1']},{info['scaled_margin']:.2f})")
        else:
            parts.append(f"{short_name}:{info['top1']}({info['scaled_margin']:.2f})")
    return " | ".join(parts)


def evaluate():
    summary_dir = vectorDB.get_summary_db_dir()
    panel = vectorizer.get_selector_model_weights()
    existing_dbs = [
        m for m, _ in panel if os.path.exists(vectorDB.get_model_summary_db_path(m))
    ]
    if not existing_dbs:
        print(
            f"No project summary DBs found in {summary_dir}. "
            "Run `question` first to index projects."
        )
        sys.exit(1)

    min_margin = vectorizer.get_selector_min_margin()
    print(f"Selector panel ({len(panel)}): {', '.join(f'{m} (w={w:g})' for m, w in panel)}")
    print(f"Min scaled margin: {min_margin:.2f}\n")

    correct = 0
    wrong = 0
    ties = 0
    all_abstained = 0
    per_project_correct = defaultdict(int)
    per_project_total = defaultdict(int)

    for idx, (prompt, expected) in enumerate(EVAL_PROMPTS, start=1):
        res = vectorDB.select_project_consensus(prompt)
        per_project_total[expected] += 1

        if res.status == "selected" and res.project_name == expected:
            correct += 1
            per_project_correct[expected] += 1
            tag = "PASS"
        elif res.status == "selected":
            wrong += 1
            tag = "MISS"
        elif res.status == "tie":
            ties += 1
            tag = "TIE "
        else:
            all_abstained += 1
            tag = "ABST"

        vote_summary = _format_model_votes(res.per_model)
        picked_str = res.project_name if res.status == "selected" else f"{res.status}({', '.join(res.candidates)})"
        print(f"[{tag}] #{idx:02d} expected={expected} | result={picked_str}")
        print(f"       prompt: {prompt}")
        print(f"       votes : {vote_summary}")

    total = len(EVAL_PROMPTS)
    committed = correct + wrong
    precision = (correct / committed) if committed > 0 else 1.0

    print("\n" + "=" * 68)
    print(f"Overall Correct        : {correct}/{total} ({correct / total:.1%})")
    print(f"Wrong Selections       : {wrong}/{total} ({wrong / total:.1%})")
    print(f"Ended Early (Ties)     : {ties}/{total} ({ties / total:.1%})")
    print(f"Ended Early (Abstained): {all_abstained}/{total} ({all_abstained / total:.1%})")
    print(f"Precision When Selected: {correct}/{committed} ({precision:.1%})")
    print("\nPer-project Correct:")
    for project in sorted(per_project_total):
        c = per_project_correct[project]
        t = per_project_total[project]
        print(f"  {project:28s} {c}/{t} ({c / t:.0%})")


if __name__ == "__main__":
    evaluate()
