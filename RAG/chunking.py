from os import path
import os
from dotenv import load_dotenv
from RAG import vectorDB
from RAG import vectorizer

load_dotenv()

CHUNK_SIZE = 1500 #Characters
CHUNK_OVERLAP = 150 #Characters
MAX_FILE_SIZE = 5 * 1024 * 1024 #Bytes (5 MB)

#Doesn't currently account for file changes
def run_discovery_update():
    projects = discover_projects()
    for project in projects:
        upload_project(project)
    
def get_project_readme(project_name):
    path = os.path.expanduser(os.getenv("PROJECT_DIR")+project_name+"/")
    if not os.path.exists(path) or not os.path.isdir(path):
        return ""
    files = os.listdir(path)
    readmes = [f for f in files if f.startswith("README")]
    if len(readmes) == 0:
        return ""
    with open(path + readmes[0], "r") as f:
        content = f.read()
        return content

def discover_projects():
    projects = [directory for directory in os.listdir(os.path.expanduser(os.getenv("PROJECT_DIR")))]
    current_projects = vectorDB.get_project_names()

    return [project for project in projects if project not in current_projects]

def upload_project(project_name):
    print("Project " + project_name + " has not been added yet")
    readme_content = get_project_readme(project_name)
    if readme_content == "":
        print("No README found for project " + project_name)
        return
    vectorDB.add_project_readme(project_name, readme_content)

    file_paths = []
    queue = [path.join(os.getenv("PROJECT_DIR"), project_name)]
    while len(queue) > 0:
        current_path = os.path.expanduser(queue.pop(0))
        if path.isfile(current_path) and not ("node_modules" in current_path or ".git" in current_path or "__pycache__" in current_path or ".venv" in current_path):
            file_paths.append(current_path)
        elif path.isdir(current_path) and not ("node_modules" in current_path or ".git" in current_path or "__pycache__" in current_path or ".venv" in current_path):
            for item in os.listdir(current_path):
                queue.append(path.join(current_path, item))
    
    for file_path in file_paths:
        chunks = create_chunks(file_path, project_name)
        for chunk in chunks:
            document = f"Project Name: {project_name}\nFile Path: {file_path}\nChunk Index: {chunk['metadata']['chunk_index']}\nOffset: {chunk['metadata']['offset']}\nContent: {chunk['page_content']}"
            embedded_chunk = {"embedding": vectorizer.encode_document(document), "metadata": chunk["metadata"]}
            vectorDB.add_embedding(embedded_chunk, os.path.expanduser(os.path.join(os.getenv("PROJECTDB_DIRECTORY"), project_name, os.getenv("VECTORDB_PATH"))))
    print("Project " + project_name + " has been added")


#Only text chunks for now (pdfs in the future to allow for diagrams etc)
def create_chunks(file_path, project_name): 
    chunks = []
    chunk_index = 0
    try:
        if os.path.getsize(file_path) > MAX_FILE_SIZE:
            print(f"Skipping (exceeds max file size): {file_path}")
            return []
        with open(file_path, "r", encoding="utf-8", newline="") as f:
            content = f.read()
            step = CHUNK_SIZE - CHUNK_OVERLAP
            for chunk_index, start in enumerate(range(0, len(content), step)):
                end = min(start + CHUNK_SIZE, len(content))
                text = content[start:end]

                byte_offset = len(content[:start].encode("utf-8"))
                char_size = len(text)

                chunks.append({
                    "page_content": text,
                    "metadata": {
                        "source": file_path,
                        "chunk_index": chunk_index,
                        "offset": byte_offset,
                        "project_name": project_name,
                        "size": char_size,
                    },
                })
                if end == len(content):
                    break
    except:
        print("Skipping: " + file_path)
        return []
    return chunks
    
def read_chunk(metadata):
    with open(metadata["source"], "r", encoding="utf-8", newline="") as f:
        f.seek(metadata["offset"])
        chunk = f.read(metadata["size"])
        return chunk