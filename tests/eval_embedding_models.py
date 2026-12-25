"""Benchmark individual embedding models and consensus panels on project selection.

Reuses EVAL_PROMPTS from tests/eval_project_selection.py and encodes your project
READMEs in memory (does NOT modify RAG/Storage/).

Run all models (downloads any models not yet cached on Hugging Face):
    .venv/bin/python tests/eval_embedding_models.py

Run only already-cached models (no downloads):
    .venv/bin/python tests/eval_embedding_models.py --local-only

Run specific model(s):
    .venv/bin/python tests/eval_embedding_models.py --models unsloth/embeddinggemma-300m BAAI/bge-small-en-v1.5
"""

import argparse
import os
import sys
import time

# Ensure project root is on sys.path when invoked directly as a script
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from sentence_transformers import SentenceTransformer

from RAG import chunking, vectorDB, vectorizer
from RAG.vectorizer import (
    KNOWN_MODEL_SPECS,
    ModelSpec,
    encode_doc_with_spec,
    encode_query_with_spec,
)
from tests.eval_project_selection import EVAL_PROMPTS

CANDIDATE_MODEL_NAMES: list[str] = [
    "unsloth/embeddinggemma-300m",
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-base-en-v1.5",
    "intfloat/e5-small-v2",
]

CANDIDATE_MODELS: list[ModelSpec] = [
    KNOWN_MODEL_SPECS[name] for name in CANDIDATE_MODEL_NAMES
]


def load_project_readmes() -> dict[str, str]:
    docs: dict[str, str] = {}
    for project in chunking.discover_projects():
        readme = chunking.get_project_readme(project)
        if readme:
            docs[project] = f"Project Name: {project}\nReadme: {readme}"
    return docs


def load_model_timed_from_cache(
    model_name: str, local_only: bool
) -> tuple[SentenceTransformer, float, bool]:
    """Load a SentenceTransformer while timing only the local cache load.

    Returns (model, load_seconds, was_downloaded).
    """
    downloaded = False

    if not os.path.isdir(model_name):
        try:
            snapshot_download(model_name, local_files_only=True)
        except (LocalEntryNotFoundError, OSError):
            if local_only:
                raise
            print("  Not in local cache — downloading (excluded from load time)...")
            snapshot_download(model_name)
            downloaded = True

    try:
        t0 = time.perf_counter()
        model = SentenceTransformer(model_name, local_files_only=True)
        load_s = time.perf_counter() - t0
        return model, load_s, downloaded
    except (LocalEntryNotFoundError, OSError):
        if local_only or downloaded:
            raise
        # Handle incomplete local cache by completing the download first, then re-timing
        print("  Incomplete local cache — downloading (excluded from load time)...")
        snapshot_download(model_name)
        t0 = time.perf_counter()
        model = SentenceTransformer(model_name, local_files_only=True)
        load_s = time.perf_counter() - t0
        return model, load_s, True


def evaluate_model(spec: ModelSpec, project_docs: dict[str, str], local_only: bool) -> dict:
    model, load_s, downloaded = load_model_timed_from_cache(
        spec.name, local_only=local_only
    )

    # Embed all project READMEs in memory
    t_doc0 = time.perf_counter()
    doc_embeddings = {
        project: encode_doc_with_spec(model, spec, doc_text)
        for project, doc_text in project_docs.items()
    }
    doc_s = time.perf_counter() - t_doc0
    dim = len(next(iter(doc_embeddings.values())))

    top1 = 0
    top2 = 0
    mrr = 0.0
    scaled_margins: list[float] = []
    misses: list[tuple[int, str, str, list[tuple[str, float]]]] = []
    prompt_scores: list[dict[str, float]] = []

    t_q0 = time.perf_counter()
    for idx, (prompt, expected) in enumerate(EVAL_PROMPTS, start=1):
        q_emb = encode_query_with_spec(model, spec, prompt)
        score_map = {
            project: float(vectorizer.compute_cosine_similarity(q_emb, d_emb))
            for project, d_emb in doc_embeddings.items()
        }
        prompt_scores.append(score_map)

        ranked = sorted(
            ((score, project) for project, score in score_map.items()),
            key=lambda x: x[0],
            reverse=True,
        )
        names = [project for _, project in ranked]
        scores = [score for score, _ in ranked]

        rank = names.index(expected) + 1 if expected in names else None
        if rank == 1:
            top1 += 1
        else:
            misses.append((idx, prompt, expected, list(zip(names[:3], scores[:3]))))

        if rank is not None and rank <= 2:
            top2 += 1
        if rank is not None:
            mrr += 1.0 / rank

        if expected in score_map and len(scores) > 1:
            expected_score = score_map[expected]
            best_other_score = max(s for p, s in score_map.items() if p != expected)
            spread = scores[0] - scores[-1]
            scaled_margin = (expected_score - best_other_score) / spread if spread > 0 else 0.0
            scaled_margins.append(scaled_margin)

    query_ms = ((time.perf_counter() - t_q0) / len(EVAL_PROMPTS)) * 1000.0
    total = len(EVAL_PROMPTS)

    return {
        "name": spec.name,
        "note": spec.note,
        "dim": dim,
        "top1": top1,
        "top2": top2,
        "total": total,
        "mrr": mrr / total,
        "avg_scaled_margin": sum(scaled_margins) / len(scaled_margins) if scaled_margins else 0.0,
        "load_s": load_s,
        "downloaded": downloaded,
        "doc_s": doc_s,
        "query_ms": query_ms,
        "misses": misses,
        "prompt_scores": prompt_scores,
    }


def evaluate_consensus_panel(
    panel_name: str,
    model_names: list[str],
    results_by_name: dict[str, dict],
    min_margins: list[float],
) -> None:
    if any(name not in results_by_name for name in model_names):
        return

    weights = [(name, 1.0) for name in model_names]
    total = len(EVAL_PROMPTS)
    print(f"\nConsensus Panel: {panel_name}")
    print(f"  Models: {', '.join(model_names)}")
    print(
        f"  {'MinMargin':>9s} {'Correct':>11s} {'Wrong':>7s} {'Ties':>6s} "
        f"{'Abst':>6s} {'SelPrec':>9s}"
    )
    print("  " + "-" * 54)

    for margin in min_margins:
        correct = 0
        wrong = 0
        ties = 0
        abstained = 0
        for prompt_idx, (_, expected) in enumerate(EVAL_PROMPTS):
            per_model_scores = {
                name: results_by_name[name]["prompt_scores"][prompt_idx]
                for name in model_names
            }
            res = vectorDB.tally_consensus_votes(
                per_model_scores=per_model_scores,
                model_weights=weights,
                min_margin=margin,
            )
            if res.status == "selected" and res.project_name == expected:
                correct += 1
            elif res.status == "selected":
                wrong += 1
            elif res.status == "tie":
                ties += 1
            else:
                abstained += 1

        committed = correct + wrong
        sel_prec = f"{correct / committed:.1%}" if committed > 0 else "N/A"
        correct_s = f"{correct}/{total} ({correct / total:.0%})"
        print(
            f"  {margin:9.2f} {correct_s:>11s} {wrong:7d} {ties:6d} "
            f"{abstained:6d} {sel_prec:>9s}"
        )


def main():
    parser = argparse.ArgumentParser(description="Benchmark embedding models on project selection.")
    parser.add_argument(
        "--models",
        nargs="+",
        help="Optional list of Hugging Face model names to test instead of the default selection.",
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Only load models already cached locally (skip uncached models without downloading).",
    )
    args = parser.parse_args()

    project_docs = load_project_readmes()
    if not project_docs:
        print("No project READMEs found in PROJECT_DIR.")
        sys.exit(1)

    if args.models:
        specs = [vectorizer.get_model_spec(name) for name in args.models]
    else:
        specs = CANDIDATE_MODELS

    print(f"Loaded {len(project_docs)} project READMEs: {', '.join(sorted(project_docs))}")
    print(f"Evaluating {len(specs)} model(s) across {len(EVAL_PROMPTS)} prompts...\n")

    results: list[dict] = []
    for spec in specs:
        print(f"--- Testing: {spec.name}" + (f" ({spec.note})" if spec.note else "") + " ---")
        try:
            res = evaluate_model(spec, project_docs, local_only=args.local_only)
            results.append(res)
            source_label = "downloaded" if res["downloaded"] else "cache"
            print(
                f"Top-1: {res['top1']}/{res['total']} ({res['top1']/res['total']:.1%}) | "
                f"Top-2: {res['top2']}/{res['total']} ({res['top2']/res['total']:.1%}) | "
                f"MRR: {res['mrr']:.3f} | Scaled Margin: {res['avg_scaled_margin']:+.3f} | "
                f"Dim: {res['dim']} | Load: {res['load_s']:.2f}s ({source_label}) | "
                f"Query: {res['query_ms']:.1f}ms"
            )
            for idx, prompt, expected, top3 in res["misses"]:
                top3_str = ", ".join(f"{n} ({s:.3f})" for n, s in top3)
                print(f"  MISS #{idx:02d} expected={expected}: {prompt}")
                print(f"           top-3: {top3_str}")
        except Exception as exc:
            print(f"  SKIPPED/ERROR: {exc}")
        print()

    if not results:
        print("No models completed evaluation.")
        sys.exit(1)

    results_by_name = {r["name"]: r for r in results}
    results.sort(key=lambda r: (r["top1"], r["mrr"], r["avg_scaled_margin"]), reverse=True)

    print("=" * 102)
    print(
        f"{'Model':42s} {'Top-1':>11s} {'Top-2':>11s} {'MRR':>6s} "
        f"{'ScMargin':>8s} {'Dim':>5s} {'Load':>7s} {'ms/q':>7s}"
    )
    print("-" * 102)
    for r in results:
        top1_s = f"{r['top1']}/{r['total']} ({r['top1']/r['total']:.0%})"
        top2_s = f"{r['top2']}/{r['total']} ({r['top2']/r['total']:.0%})"
        print(
            f"{r['name']:42s} {top1_s:>11s} {top2_s:>11s} {r['mrr']:6.3f} "
            f"{r['avg_scaled_margin']:+8.3f} {r['dim']:5d} {r['load_s']:6.2f}s {r['query_ms']:6.1f}"
        )

    margins_to_test = [0.0, 0.05, 0.10, 0.15, 0.20]
    configured_panel = vectorizer.get_selector_model_names()
    if len(configured_panel) >= 2:
        evaluate_consensus_panel(
            "Configured Panel (constants.py)",
            configured_panel,
            results_by_name,
            margins_to_test,
        )
    if len(results) > len(configured_panel):
        evaluate_consensus_panel(
            f"All Evaluated Models ({len(results)})",
            [r["name"] for r in results],
            results_by_name,
            margins_to_test,
        )


if __name__ == "__main__":
    main()
