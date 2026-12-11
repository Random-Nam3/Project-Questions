from os import path
import os
from dotenv import load_dotenv
import vectorDB

load_dotenv()

CHUNK_SIZE = 300
CHUNK_OVERLAP = 25

def run_discovery_update():
    projects = discover_projects()
    for project in projects:
        upload_project(project)
    
def discover_projects():
    projects = [directory for directory in os.listdir(os.getenv("PROJECT_DIR"))]
    current_projects = vectorDB.get_project_names()

    return [project for project in projects if project not in current_projects]

def upload_project(project_name):
    file_paths = []
    queue = [path.join(os.getenv("PROJECT_DIR"), project_name)]
    while len(queue) > 0:
        current_path = queue.pop(0)
        if path.isfile(current_path):
            file_paths.append(current_path)
        elif path.isdir(current_path):
            for item in os.listdir(current_path):
                queue.append(path.join(current_path, item))
    
    for file_path in file_paths:
        chunks = create_chunks(file_path, project_name)
        for chunk in chunks:
            vectorDB.add_chunk(chunk)


#Only text chunks for now (pdfs in the future to allow for diagrams etc)
def create_chunks(file_path, project_name): 
    chunks = []
    chunk_index = 0
    with open(file_path, "r") as f:
        if f.encoding != "utf-8":
            return
        text = ""
        offset = 0
        while len(f.readlines()) > 0:
            line = f.readline()
            offset += len(line.split())
            if len(text.split()) > CHUNK_SIZE:
                chunks.append({
                    "page_content": text,
                    "metadata": {
                        "source": file_path,
                        "chunk_index": chunk_index,
                        "offset" : offset,
                        "project_name": project_name
                    }
                })
                chunk_index += 1
                text = text[-CHUNK_OVERLAP:]
            else:
                text += line
    return chunks
    
def vectrize_chunk(chunk):

