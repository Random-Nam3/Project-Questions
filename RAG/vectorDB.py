from dotenv import load_dotenv
import os
import json
from RAG import vectorizer

load_dotenv()

#Due to the small scope of the data, we load everything into memory
#For larger datasets, consider using an optimised vector database


def get_project_names() -> list[str]:
    project_names = set()
    with open(os.getenv("METADATA_PATH")) as f:
        while line := f.readline():
            project_names.add(line.strip())
    print(project_names)
    return list(project_names)

def get_similar_chunks(query_embedding,top_k=5) -> dict:
    with open(os.getenv("VECTORDB_PATH"),"r") as f:
        chunks = []
        for line in f:
            line_data = json.loads(line)
            similarity = vectorizer.compute_cosine_similarity(query_embedding,line_data["embedding"])
            chunks.append((similarity,line_data["metadata"]))
        chunks.sort(key=lambda x: x[0], reverse=True)
        return chunks[:top_k]

def add_chunk(chunk) -> None:
    vectorized_chunk = vectorizer.encode(str(chunk))
    if chunk["metadata"]["project_name"] not in get_project_names(): #Slow as I need to figure out how additional files work
        with open(os.getenv("METADATA_PATH"), "a") as f:
            f.write(chunk["metadata"]["project_name"] + "\n")
    with open(os.getenv("VECTORDB_PATH"), "a") as f:
        json.dump({"embedding": vectorized_chunk, "metadata": chunk["metadata"]}, f)
        f.write("\n")
