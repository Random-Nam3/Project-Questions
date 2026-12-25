from dataclasses import dataclass
import numpy as np
import constants


@dataclass(frozen=True)
class ModelSpec:
    name: str
    query_prefix: str = ""
    doc_prefix: str = ""
    note: str = ""


KNOWN_MODEL_SPECS: dict[str, ModelSpec] = {
    "unsloth/embeddinggemma-300m": ModelSpec(
        name="unsloth/embeddinggemma-300m",
        note="current baseline (300M, asymmetric prompts)",
    ),
    "sentence-transformers/all-MiniLM-L6-v2": ModelSpec(
        name="sentence-transformers/all-MiniLM-L6-v2",
        note="tiny & fast (22M, ~90MB)",
    ),
    "BAAI/bge-small-en-v1.5": ModelSpec(
        name="BAAI/bge-small-en-v1.5",
        query_prefix="Represent this sentence for searching relevant passages: ",
        note="small English retrieval (33M, ~130MB)",
    ),
    "BAAI/bge-base-en-v1.5": ModelSpec(
        name="BAAI/bge-base-en-v1.5",
        query_prefix="Represent this sentence for searching relevant passages: ",
        note="mid-size English retrieval (109M, ~440MB)",
    ),
    "BAAI/bge-large-en-v1.5": ModelSpec(
        name="BAAI/bge-large-en-v1.5",
        query_prefix="Represent this sentence for searching relevant passages: ",
        note="large English retrieval (335M)",
    ),
    "intfloat/e5-small-v2": ModelSpec(
        name="intfloat/e5-small-v2",
        query_prefix="query: ",
        doc_prefix="passage: ",
        note="small asymmetric E5 (33M, ~130MB)",
    ),
    "intfloat/e5-base-v2": ModelSpec(
        name="intfloat/e5-base-v2",
        query_prefix="query: ",
        doc_prefix="passage: ",
        note="base asymmetric E5 (109M)",
    ),
    "intfloat/e5-large-v2": ModelSpec(
        name="intfloat/e5-large-v2",
        query_prefix="query: ",
        doc_prefix="passage: ",
        note="large asymmetric E5 (335M)",
    ),
}

_models: dict[str, object] = {}


def get_default_model_name() -> str:
    return constants.VECTORIZER_MODEL_NAME


def get_model_spec(model_name: str) -> ModelSpec:
    return KNOWN_MODEL_SPECS.get(model_name, ModelSpec(name=model_name))


def get_selector_model_weights() -> list[tuple[str, float]]:
    entries = constants.PROJECT_SELECTOR_MODELS
    if not entries:
        return [(get_default_model_name(), 1.0)]

    result: list[tuple[str, float]] = []
    seen: set[str] = set()
    for entry in entries:
        if isinstance(entry, str):
            name = entry.strip()
            weight = 1.0
        elif isinstance(entry, tuple) and len(entry) == 2:
            raw_name, raw_weight = entry
            name = str(raw_name).strip()
            try:
                weight = float(raw_weight)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid weight in PROJECT_SELECTOR_MODELS entry '{entry}'"
                ) from exc
        else:
            raise ValueError(
                f"Invalid PROJECT_SELECTOR_MODELS entry '{entry}': expected str or (name, weight)"
            )

        if not name:
            raise ValueError(f"Empty model name in PROJECT_SELECTOR_MODELS entry '{entry}'")
        if weight <= 0:
            raise ValueError(
                f"Model weight must be positive in PROJECT_SELECTOR_MODELS entry '{entry}'"
            )
        if name in seen:
            raise ValueError(f"Duplicate model '{name}' in PROJECT_SELECTOR_MODELS")

        seen.add(name)
        result.append((name, weight))

    if not result:
        return [(get_default_model_name(), 1.0)]
    return result


def get_selector_model_names() -> list[str]:
    return [name for name, _ in get_selector_model_weights()]


def get_selector_min_margin() -> float:
    try:
        margin = float(constants.PROJECT_SELECTOR_MIN_MARGIN)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid PROJECT_SELECTOR_MIN_MARGIN value: '{constants.PROJECT_SELECTOR_MIN_MARGIN}'"
        ) from exc
    if not (0.0 <= margin < 1.0):
        raise ValueError(
            f"PROJECT_SELECTOR_MIN_MARGIN must be in [0.0, 1.0), got {margin}"
        )
    return margin


def get_model(model_name: str | None = None, local_files_only: bool = True):
    name = model_name or get_default_model_name()
    if name not in _models:
        from sentence_transformers import SentenceTransformer

        try:
            _models[name] = SentenceTransformer(name, local_files_only=local_files_only)
        except Exception as exc:
            if local_files_only:
                raise RuntimeError(
                    f"Failed to load embedding model '{name}' from local cache. "
                    f"Download it first (e.g. `.venv/bin/python tests/eval_embedding_models.py --models {name}`)."
                ) from exc
            raise
    return _models[name]


def encode_query_with_spec(model, spec: ModelSpec, text: str) -> list[float]:
    if spec.query_prefix:
        return model.encode(spec.query_prefix + text).tolist()
    if "query" in getattr(model, "prompts", {}):
        return model.encode_query(text).tolist()
    return model.encode(text).tolist()


def encode_doc_with_spec(model, spec: ModelSpec, text: str) -> list[float]:
    if spec.doc_prefix:
        return model.encode(spec.doc_prefix + text).tolist()
    if "document" in getattr(model, "prompts", {}):
        return model.encode_document(text).tolist()
    return model.encode(text).tolist()


def encode_query(text: str, model_name: str | None = None) -> list[float]:
    name = model_name or get_default_model_name()
    model = get_model(name)
    spec = get_model_spec(name)
    return encode_query_with_spec(model, spec, text)


def encode_document(text: str, model_name: str | None = None) -> list[float]:
    name = model_name or get_default_model_name()
    model = get_model(name)
    spec = get_model_spec(name)
    return encode_doc_with_spec(model, spec, text)


def encode_query_multi(
    text: str, model_names: list[str] | None = None
) -> dict[str, list[float]]:
    names = model_names if model_names is not None else get_selector_model_names()
    return {name: encode_query(text, model_name=name) for name in names}


def compute_cosine_similarity(embedding1: list[float], embedding2: list[float]) -> float:
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)
    denom = norm1 * norm2
    if denom == 0:
        return 0.0
    return float(np.dot(embedding1, embedding2) / denom)
