"""Benchmark a selection of embedding models against the project-selection evaluation.

Reuses EVAL_PROMPTS from tests/eval_project_selection.py and encodes your project
READMEs in memory (does NOT modify RAG/Storage/).

Note: Run this twice for accurate Load timings — the first run may include
downloading uncached models from Hugging Face. For the cleanest local load-time
comparison after downloading, re-run with `--local-only`.

Run all models (downloads any models not yet cached on Hugging Face):
    .venv/bin/python tests/eval_embedding_models.py

Run only already-cached models (no downloads):
    .venv/bin/python tests/eval_embedding_models.py --local-only

Run specific model(s):
    .venv/bin/python tests/eval_embedding_models.py --models unsloth/embeddinggemma-300m BAAI/bge-small-en-v1.5
"""

import argparse
from dataclasses import dataclass
import os
import sys
import time

# Ensure project root is on sys.path when invoked directly as a script
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from RAG import chunking, vectorizer
from tests.eval_project_selection import EVAL_PROMPTS

load_dotenv()


@dataclass(frozen=True)
class ModelSpec:
    name: str
    query_prefix: str = ""
    doc_prefix: str = ""
    note: str = ""


# Curated small selection of local embedding models (current baseline + light/strong alternatives)
CANDIDATE_MODELS: list[ModelSpec] = [
    ModelSpec(
        name="unsloth/embeddinggemma-300m",
        note="current baseline (300M, asymmetric prompts)",
    ),
    ModelSpec(
        name="sentence-transformers/all-MiniLM-L6-v2",
        note="tiny & fast (22M, ~90MB)",
    ),
    ModelSpec(
        name="BAAI/bge-small-en-v1.5",
        query_prefix="Represent this sentence for searching relevant passages: ",
        note="small English retrieval (33M, ~130MB)",
    ),
    ModelSpec(
        name="BAAI/bge-base-en-v1.5",
        query_prefix="Represent this sentence for searching relevant passages: ",
        note="mid-size English retrieval (109M, ~440MB)",
    ),
    ModelSpec(
        name="intfloat/e5-small-v2",
        query_prefix="query: ",
        doc_prefix="passage: ",
        note="small asymmetric E5 (33M, ~130MB)",
    ),
]


def load_project_readmes() -> dict[str, str]:
    docs: dict[str, str] = {}
    for project in chunking.discover_projects():
        readme = chunking.get_project_readme(project)
        if readme:
            docs[project] = f"Project Name: {project}\nReadme: {readme}"
    return docs


def encode_query_with_spec(model: SentenceTransformer, spec: ModelSpec, text: str) -> list[float]:
    if spec.query_prefix:
        return model.encode(spec.query_prefix + text).tolist()
    if "query" in getattr(model, "prompts", {}):
        return model.encode_query(text).tolist()
    return model.encode(text).tolist()


def encode_doc_with_spec(model: SentenceTransformer, spec: ModelSpec, text: str) -> list[float]:
    if spec.doc_prefix:
        return model.encode(spec.doc_prefix + text).tolist()
    if "document" in getattr(model, "prompts", {}):
        return model.encode_document(text).tolist()
    return model.encode(text).tolist()


def evaluate_model(spec: ModelSpec, project_docs: dict[str, str], local_only: bool) -> dict:
    t0 = time.perf_counter()
    model = SentenceTransformer(spec.name, local_files_only=local_only)
    load_s = time.perf_counter() - t0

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

    t_q0 = time.perf_counter()
    for idx, (prompt, expected) in enumerate(EVAL_PROMPTS, start=1):
        q_emb = encode_query_with_spec(model, spec, prompt)
        ranked = sorted(
            (
                (float(vectorizer.compute_cosine_similarity(q_emb, d_emb)), project)
                for project, d_emb in doc_embeddings.items()
            ),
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

        score_by_project = dict(zip(names, scores))
        if expected in score_by_project and len(scores) > 1:
            expected_score = score_by_project[expected]
            best_other_score = max(s for p, s in score_by_project.items() if p != expected)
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
        "doc_s": doc_s,
        "query_ms": query_ms,
        "misses": misses,
    }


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
        known = {m.name: m for m in CANDIDATE_MODELS}
        specs = [known.get(name, ModelSpec(name=name)) for name in args.models]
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
            print(
                f"Top-1: {res['top1']}/{res['total']} ({res['top1']/res['total']:.1%}) | "
                f"Top-2: {res['top2']}/{res['total']} ({res['top2']/res['total']:.1%}) | "
                f"MRR: {res['mrr']:.3f} | Scaled Margin: {res['avg_scaled_margin']:+.3f} | "
                f"Dim: {res['dim']} | Load: {res['load_s']:.2f}s | Query: {res['query_ms']:.1f}ms"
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

    if not args.local_only:
        print(
            "\nNote: Run a second time with `--local-only` for accurate Load timings, "
            "since the first run may include downloading models from Hugging Face."
        )


if __name__ == "__main__":
    main()
