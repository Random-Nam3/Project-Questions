import os
import numpy as np
from dotenv import load_dotenv

load_dotenv()

_model = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        model_name = os.getenv("VECTORIZER_MODEL_NAME", "unsloth/embeddinggemma-300m")
        _model = SentenceTransformer(model_name, local_files_only=True)
    return _model


def encode_query(text: str) -> list[float]:
    return get_model().encode_query(text).tolist()


def encode_document(text: str) -> list[float]:
    return get_model().encode_document(text).tolist()


def compute_cosine_similarity(embedding1: list[float], embedding2: list[float]) -> float:
    return np.dot(embedding1, embedding2) / (np.linalg.norm(embedding1) * np.linalg.norm(embedding2))