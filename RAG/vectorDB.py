from dotenv import load_dotenv
import os
import json
import shutil
from RAG import vectorizer

load_dotenv()

#Due to the small scope of the data, we load everything into memory
#For larger datasets, consider using an optimised vector database


def get_project_names() -> list[str]:
    projects_dir = os.path.expanduser(os.getenv("PROJECTDB_DIRECTORY"))
    if not os.path.exists(projects_dir):
        return []
    return [name for name in os.listdir(projects_dir)]

def get_similar_chunks(query_embedding,db_path:str,top_k=5) -> dict:
    with open(db_path,"r") as f:
        chunks = []
        for line in f:
            line_data = json.loads(line)
            similarity = vectorizer.compute_cosine_similarity(query_embedding,line_data["embedding"])
            chunks.append((similarity,line_data["metadata"]))
        chunks.sort(key=lambda x: x[0], reverse=True)
        return chunks[:top_k]

def add_project_readme(project_name, readme_content) -> None:
    document = f"Project Name: {project_name}\nReadme: {readme_content}"
    embedding = vectorizer.encode_document(document)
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
    if parent and not os.path.exists(parent):
        os.makedirs(parent)
    with open(path, "a") as f:
        json.dump(embedding, f)
        f.write("\n")


def delete_all_databases() -> None:
    projects_dir = os.path.expanduser(os.getenv("PROJECTDB_DIRECTORY"))
    summary_db = os.path.expanduser(os.getenv("PROJECT_SUMMARY_DB"))
    deleted = []

    if os.path.exists(projects_dir):
        for entry in os.listdir(projects_dir):
            entry_path = os.path.join(projects_dir, entry)
            if os.path.isdir(entry_path):
                shutil.rmtree(entry_path)
            else:
                os.remove(entry_path)
            deleted.append(entry_path)
    else:
        os.makedirs(projects_dir, exist_ok=True)

    if os.path.exists(summary_db):
        os.remove(summary_db)
        deleted.append(summary_db)

    if deleted:
        print("Deleted vector databases:")
        for p in deleted:
            print(f"  - {p}")
    else:
        print("No vector databases found to delete.")
