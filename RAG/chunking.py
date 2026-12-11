from os import path
import os
from dotenv import load_dotenv
from RAG import vectorDB

load_dotenv()

CHUNK_SIZE = 300
CHUNK_OVERLAP = 25

#Doesn't currently account for file changes
def run_discovery_update():
    print("this has run")
    projects = discover_projects()
    for project in projects:
        upload_project(project)
    
def discover_projects():
    print(os.listdir(os.path.expanduser(os.getenv("PROJECT_DIR"))))
    projects = [directory for directory in os.listdir(os.path.expanduser(os.getenv("PROJECT_DIR")))]
    current_projects = vectorDB.get_project_names()

    return [project for project in projects if project not in current_projects]

def upload_project(project_name):
    print("Project " + project_name + " has not been added yet")
    file_paths = []
    queue = [path.join(os.getenv("PROJECT_DIR"), project_name)]
    while len(queue) > 0:
        current_path = os.path.expanduser(queue.pop(0))
        if path.isfile(current_path) and not ("node_modules" in current_path or ".git" in current_path or "__pycache__" in current_path):
            file_paths.append(current_path)
        elif path.isdir(current_path) and not ("node_modules" in current_path or ".git" in current_path or "__pycache__" in current_path):
            for item in os.listdir(current_path):
                queue.append(path.join(current_path, item))
    
    for file_path in file_paths:
        chunks = create_chunks(file_path, project_name)
        for chunk in chunks:
            vectorDB.add_chunk(chunk)
    print("Project " + project_name + " has been added")


#Only text chunks for now (pdfs in the future to allow for diagrams etc)
def create_chunks(file_path, project_name): 
    chunks = []
    chunk_index = 0
    try:
        with open(file_path, "r") as f:
            if f.encoding != "UTF-8":
                print("Skipping: " + file_path)
                return []
            text = ""
            offset = 0
            lines = f.readlines()
            while len(lines) > 0: 
                line = lines.pop(0)
                offset += len(line.split())
                if len(text.split()) > CHUNK_SIZE:
                    chunks.append({
                        "page_content": text,
                        "metadata": {
                            "source": file_path,
                            "chunk_index": chunk_index,
                            "offset" : offset,
                            "project_name": project_name,
                            "size": len(text.split())
                        }
                    })
                    chunk_index += 1
                    text = text[-CHUNK_OVERLAP:]
                else:
                    text += line
    except:
        print("Skipping: " + file_path)
        return []
    return chunks
    
def read_chunks(metadata_queue):
    for metadata in metadata_queue:
        with open(metadata["source"], "r") as f:
            f.seek(metadata["offset"])
            chunk = f.read(metadata["size"])
            yield chunk