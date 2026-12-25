# Paths & Storage
PROJECT_DIR = "~/Projects/"
PROJECTDB_DIRECTORY = "RAG/Storage/Projects/"
VECTORDB_PATH = "VectorDB.txt"
PROJECT_SUMMARY_DB_DIR = "RAG/Storage/project_summary_dbs/"

# Models
LLM_MODEL = "meta-llama/Llama-3.2-1B-Instruct"
VECTORIZER_MODEL_NAME = "unsloth/embeddinggemma-300m"

# Consensus Project Selection
# Entries may be model name strings (default weight 1.0) or (model_name, weight) tuples.
PROJECT_SELECTOR_MODELS: list[str | tuple[str, float]] = [
    "unsloth/embeddinggemma-300m",
    "intfloat/e5-small-v2",
    "BAAI/bge-base-en-v1.5",
]
PROJECT_SELECTOR_MIN_MARGIN = 0.15

# Chunking & Discovery
CHUNK_SIZE = 1500  # Characters
CHUNK_OVERLAP = 150  # Characters
MAX_FILE_SIZE = 1 * 1024 * 1024  # Bytes (1 MB)
DEFAULT_IGNORED_DIRS = {".git", "node_modules", "__pycache__", ".venv"}
README_HASH_KEY = "__readme__"

# LLM Prompts
SYSTEM_PROMPT = (
    "You are an assistant answering questions about a user's projects. "
    "Answer the user query with the context given citing the information when possible."
)

NO_CONSENSUS_SYSTEM_PROMPT = (
    "You are an assistant helping a user ask questions about their local projects. "
    "Project selection could not confidently identify a single project for the user's "
    "question, so no project files were retrieved. Do not guess or invent details about "
    "any project. Briefly explain that the question was ambiguous and ask the user to "
    "clarify which project they mean."
)
