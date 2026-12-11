import numpy as np
from sentence_transformers import SentenceTransformer
import os
from dotenv import load_dotenv

load_dotenv()

model = SentenceTransformer("unsloth/embeddinggemma-300m", local_files_only=True)

def encode(text: str) -> list[float]:
    return model.encode(text).tolist()

def compute_cosine_similarity(embedding1: list[float], embedding2: list[float]) -> float:
    return np.dot(embedding1, embedding2) / (np.linalg.norm(embedding1) * np.linalg.norm(embedding2))