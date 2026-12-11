from RAG import vectorDB
from RAG import chunking
from RAG import vectorizer
import dotenv
import os
dotenv.load_dotenv()

if not os.path.exists(os.getenv("VECTORDB_PATH")):
    with open(os.getenv("VECTORDB_PATH"), "x") as f:
        f.write("")
if not os.path.exists(os.getenv("METADATA_PATH")):
    with open(os.getenv("METADATA_PATH"), "x") as f:
        f.write("")

chunking.run_discovery_update()

def runQuery(query) -> str:
    embedded_query = vectorizer.encode(query)
    relevant_chunks = vectorDB.get_similar_chunks(embedded_query, top_k=5)
    print(relevant_chunks)

runQuery("Multi-Cloud-Storage")