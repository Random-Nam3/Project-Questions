from dotenv import load_dotenv
import os
import json
from RAG import vectorizer

load_dotenv()

#Due to the small scope of the data, we load everything into memory
#For larger datasets, consider using an optimised vector database


def get_project_names() -> list[str]:
    return [name for name in os.listdir(os.path.expanduser(os.getenv("PROJECTDB_DIRECTORY")))]

def get_similar_chunks(query_embedding,db_path:str,top_k=5) -> dict:
    with open(db_path,"r") as f:
        chunks = []
        for line in f:
            line_data = json.loads(line)
            similarity = vectorizer.compute_cosine_similarity(query_embedding,line_data["embedding"])
            chunks.append((similarity,line_data["metadata"]))
        chunks.sort(key=lambda x: x[0], reverse=True)
        print(chunks)
        return chunks[:top_k]

def add_project_readme(project_name, readme_content) -> None:
    embedding = vectorizer.encode(str({'project_name':project_name, 'readme_content':readme_content}))
    chunk = {'embedding': embedding, 'metadata': {"project_name":project_name}}
    add_embedding(chunk, os.path.expanduser(os.getenv("PROJECT_SUMMARY_DB")))
    

def select_project(query_embedding) -> tuple[str,str]: #Currently not working as well as hoped
    project = get_similar_chunks(query_embedding, os.path.expanduser(os.getenv("PROJECT_SUMMARY_DB")), top_k=1)[0][1]["project_name"]
    project_vector_db_path = os.path.expanduser(os.path.join(os.getenv("PROJECTDB_DIRECTORY"), project, os.getenv("VECTORDB_PATH")))
    return project, project_vector_db_path

def select_project_chunks(query_embedding, projectdb_path) -> list[tuple[float,dict]]:
    return get_similar_chunks(query_embedding, projectdb_path)

def add_embedding(embedding, path) -> None:
    parent = os.path.dirname(path)
    if not os.path.exists(parent):
        os.makedirs(parent)
    with open(path, "a") as f:
        json.dump(embedding, f)
        f.write("\n")
