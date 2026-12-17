from dataclasses import dataclass
from dotenv import load_dotenv
import json
import math
import os
import shutil
from RAG import vectorizer

load_dotenv()

# Due to the small scope of the data, we load everything into memory.
# For larger datasets, consider using an optimised vector database.


@dataclass
class ProjectSelectionResult:
    status: str  # "selected" | "tie" | "all_abstained" | "no_projects"
    project_name: str | None
    project_db_path: str | None
    candidates: list[str]
    votes: dict[str, float]
    total_votes_cast: float
    panel_size: int
    per_model: dict[str, dict]


def get_project_names() -> list[str]:
    projects_dir = os.path.expanduser(os.getenv("PROJECTDB_DIRECTORY"))
    if not os.path.exists(projects_dir):
        return []
    return sorted(name for name in os.listdir(projects_dir))


def get_summary_db_dir() -> str:
    return os.path.expanduser(
        os.getenv("PROJECT_SUMMARY_DB_DIR", "RAG/Storage/project_summary_dbs/")
    )


def get_model_summary_db_path(model_name: str) -> str:
    safe_name = model_name.replace("/", "__").replace("\\", "__")
    return os.path.join(get_summary_db_dir(), f"{safe_name}.txt")


def has_project_readme(project_name: str, model_name: str) -> bool:
    db_path = get_model_summary_db_path(model_name)
    if not os.path.exists(db_path):
        return False
    with open(db_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            if json.loads(line).get("metadata", {}).get("project_name") == project_name:
                return True
    return False


def get_similar_chunks(
    query_embedding, db_path: str, top_k: int | None = 5
) -> list[tuple[float, dict]]:
    with open(db_path, "r", encoding="utf-8") as f:
        chunks = []
        for line in f:
            if not line.strip():
                continue
            line_data = json.loads(line)
            similarity = vectorizer.compute_cosine_similarity(
                query_embedding, line_data["embedding"]
            )
            chunks.append((similarity, line_data["metadata"]))
        chunks.sort(key=lambda x: x[0], reverse=True)
        return chunks if top_k is None else chunks[:top_k]


def get_project_db_path(project_name: str) -> str:
    return os.path.expanduser(
        os.path.join(
            os.getenv("PROJECTDB_DIRECTORY"), project_name, os.getenv("VECTORDB_PATH")
        )
    )


def get_project_hashes_path(project_name: str) -> str:
    return os.path.expanduser(
        os.path.join(os.getenv("PROJECTDB_DIRECTORY"), project_name, "hashes.json")
    )


def load_project_hashes(project_name: str) -> dict[str, str]:
    hashes_path = get_project_hashes_path(project_name)
    if not os.path.exists(hashes_path):
        return {}
    with open(hashes_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_project_hashes(project_name: str, hashes: dict[str, str]) -> None:
    hashes_path = get_project_hashes_path(project_name)
    parent = os.path.dirname(hashes_path)
    if parent and not os.path.exists(parent):
        os.makedirs(parent)
    with open(hashes_path, "w", encoding="utf-8") as f:
        json.dump(hashes, f, indent=2, sort_keys=True)


def remove_embeddings_by_sources(db_path: str, sources: set[str]) -> None:
    if not sources or not os.path.exists(db_path):
        return
    kept_lines = []
    with open(db_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            line_data = json.loads(line)
            if line_data.get("metadata", {}).get("source") not in sources:
                kept_lines.append(line)
    with open(db_path, "w", encoding="utf-8") as f:
        f.writelines(kept_lines)


def _remove_project_from_summary_file(db_path: str, project_name: str) -> None:
    if not os.path.exists(db_path):
        return
    kept_lines = []
    with open(db_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            line_data = json.loads(line)
            if line_data.get("metadata", {}).get("project_name") != project_name:
                kept_lines.append(line)
    with open(db_path, "w", encoding="utf-8") as f:
        f.writelines(kept_lines)


def remove_project_readme(
    project_name: str, model_names: list[str] | None = None
) -> None:
    if model_names is not None:
        paths = [get_model_summary_db_path(name) for name in model_names]
    else:
        summary_dir = get_summary_db_dir()
        if not os.path.isdir(summary_dir):
            return
        paths = [
            os.path.join(summary_dir, entry)
            for entry in os.listdir(summary_dir)
            if os.path.isfile(os.path.join(summary_dir, entry))
        ]

    for db_path in paths:
        _remove_project_from_summary_file(db_path, project_name)


def delete_project_database(project_name: str) -> None:
    project_dir = os.path.expanduser(
        os.path.join(os.getenv("PROJECTDB_DIRECTORY"), project_name)
    )
    if os.path.isdir(project_dir):
        shutil.rmtree(project_dir)
    elif os.path.exists(project_dir):
        os.remove(project_dir)
    remove_project_readme(project_name)


def add_project_readme(
    project_name: str,
    readme_content: str,
    model_names: list[str] | None = None,
) -> None:
    target_models = (
        model_names if model_names is not None else vectorizer.get_selector_model_names()
    )
    document = f"Project Name: {project_name}\nReadme: {readme_content}"
    for model_name in target_models:
        db_path = get_model_summary_db_path(model_name)
        _remove_project_from_summary_file(db_path, project_name)
        embedding = vectorizer.encode_document(document, model_name=model_name)
        chunk = {"embedding": embedding, "metadata": {"project_name": project_name}}
        add_embedding(chunk, db_path)


def tally_consensus_votes(
    per_model_scores: dict[str, dict[str, float]],
    model_weights: list[tuple[str, float]],
    min_margin: float | None = None,
) -> ProjectSelectionResult:
    margin = (
        vectorizer.get_selector_min_margin() if min_margin is None else min_margin
    )
    all_projects = sorted(
        {
            project
            for scores in per_model_scores.values()
            for project in scores
        }
    )
    if not all_projects:
        return ProjectSelectionResult(
            status="no_projects",
            project_name=None,
            project_db_path=None,
            candidates=[],
            votes={},
            total_votes_cast=0.0,
            panel_size=len(model_weights),
            per_model={},
        )

    votes: dict[str, float] = {}
    total_votes_cast = 0.0
    per_model_details: dict[str, dict] = {}

    for model_name, weight in model_weights:
        scores = per_model_scores.get(model_name, {})
        if not scores:
            per_model_details[model_name] = {
                "top1": None,
                "abstained": True,
                "scaled_margin": 0.0,
                "weight": weight,
                "scores": {},
            }
            continue

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        top1_project, top1_score = ranked[0]

        if len(ranked) == 1:
            scaled_margin = 1.0
            abstained = False
        else:
            second_score = ranked[1][1]
            min_score = ranked[-1][1]
            spread = top1_score - min_score
            scaled_margin = (top1_score - second_score) / spread if spread > 0 else 0.0
            abstained = (top1_score == second_score) or (
                margin > 0.0 and scaled_margin < margin
            )

        per_model_details[model_name] = {
            "top1": top1_project,
            "abstained": abstained,
            "scaled_margin": float(scaled_margin),
            "weight": weight,
            "scores": {proj: float(score) for proj, score in ranked},
        }

        if not abstained:
            votes[top1_project] = votes.get(top1_project, 0.0) + weight
            total_votes_cast += weight

    if total_votes_cast == 0.0:
        return ProjectSelectionResult(
            status="all_abstained",
            project_name=None,
            project_db_path=None,
            candidates=all_projects,
            votes={},
            total_votes_cast=0.0,
            panel_size=len(model_weights),
            per_model=per_model_details,
        )

    max_votes = max(votes.values())
    top_projects = sorted(
        project
        for project, vote_count in votes.items()
        if math.isclose(vote_count, max_votes, rel_tol=1e-9, abs_tol=1e-9)
    )

    if len(top_projects) > 1:
        return ProjectSelectionResult(
            status="tie",
            project_name=None,
            project_db_path=None,
            candidates=top_projects,
            votes=votes,
            total_votes_cast=total_votes_cast,
            panel_size=len(model_weights),
            per_model=per_model_details,
        )

    winner = top_projects[0]
    return ProjectSelectionResult(
        status="selected",
        project_name=winner,
        project_db_path=None,
        candidates=[winner],
        votes=votes,
        total_votes_cast=total_votes_cast,
        panel_size=len(model_weights),
        per_model=per_model_details,
    )


def select_project_consensus(
    query: str,
    min_margin: float | None = None,
    query_embeddings: dict[str, list[float]] | None = None,
) -> ProjectSelectionResult:
    model_weights = vectorizer.get_selector_model_weights()
    model_names = [name for name, _ in model_weights]
    existing_model_dbs = {
        name: get_model_summary_db_path(name)
        for name in model_names
        if os.path.exists(get_model_summary_db_path(name))
    }
    if not existing_model_dbs:
        return ProjectSelectionResult(
            status="no_projects",
            project_name=None,
            project_db_path=None,
            candidates=[],
            votes={},
            total_votes_cast=0.0,
            panel_size=len(model_weights),
            per_model={},
        )

    if query_embeddings is None:
        q_embeddings = vectorizer.encode_query_multi(
            query, model_names=list(existing_model_dbs)
        )
    else:
        q_embeddings = dict(query_embeddings)
        missing_q = [name for name in existing_model_dbs if name not in q_embeddings]
        if missing_q:
            q_embeddings.update(
                vectorizer.encode_query_multi(query, model_names=missing_q)
            )

    per_model_scores: dict[str, dict[str, float]] = {}
    for model_name, db_path in existing_model_dbs.items():
        ranked = get_similar_chunks(q_embeddings[model_name], db_path, top_k=None)
        per_model_scores[model_name] = {
            meta["project_name"]: score
            for score, meta in ranked
            if "project_name" in meta
        }

    result = tally_consensus_votes(
        per_model_scores=per_model_scores,
        model_weights=model_weights,
        min_margin=min_margin,
    )
    if result.status == "selected" and result.project_name is not None:
        result.project_db_path = get_project_db_path(result.project_name)
    return result


def select_project_chunks(query_embedding, projectdb_path) -> list[tuple[float, dict]]:
    return get_similar_chunks(query_embedding, projectdb_path)


def add_embedding(embedding, path) -> None:
    parent = os.path.dirname(path)
    if parent and not os.path.exists(parent):
        os.makedirs(parent)
    with open(path, "a", encoding="utf-8") as f:
        json.dump(embedding, f)
        f.write("\n")


def delete_all_databases() -> None:
    projects_dir = os.path.expanduser(os.getenv("PROJECTDB_DIRECTORY"))
    summary_dir = get_summary_db_dir()
    deleted = []

    for directory in (projects_dir, summary_dir):
        if os.path.exists(directory):
            for entry in os.listdir(directory):
                entry_path = os.path.join(directory, entry)
                if os.path.isdir(entry_path):
                    shutil.rmtree(entry_path)
                else:
                    os.remove(entry_path)
                deleted.append(entry_path)
        else:
            os.makedirs(directory, exist_ok=True)

    if deleted:
        print("Deleted vector databases:")
        for p in deleted:
            print(f"  - {p}")
    else:
        print("No vector databases found to delete.")
