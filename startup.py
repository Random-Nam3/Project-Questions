from RAG import chunking
import os

if not os.path.exists(os.getenv("VECTORDB_PATH")):
    with open(os.getenv("VECTORDB_PATH"), "x") as f:
        f.write("")
if not os.path.exists(os.getenv("METADATA_PATH")):
    with open(os.getenv("METADATA_PATH"), "x") as f:
        f.write("")

chunking.run_discovery_update()