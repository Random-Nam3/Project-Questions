from os import path
import os
import re
from dotenv import load_dotenv
from RAG import vectorDB
from RAG import vectorizer

load_dotenv()

CHUNK_SIZE = 1500 #Characters
CHUNK_OVERLAP = 150 #Characters
MAX_FILE_SIZE = 1 * 1024 * 1024 #Bytes (1 MB)
DEFAULT_IGNORED_DIRS = {".git", "node_modules", "__pycache__", ".venv"}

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

def _gitignore_pattern_to_regex(pattern: str, anchored: bool) -> re.Pattern:
    i = 0
    n = len(pattern)
    regex_parts = []
    while i < n:
        c = pattern[i]
        if c == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                if i + 2 < n and pattern[i + 2] == "/":
                    regex_parts.append("(?:.*/)?")
                    i += 3
                else:
                    regex_parts.append(".*")
                    i += 2
            else:
                regex_parts.append("[^/]*")
                i += 1
        elif c == "?":
            regex_parts.append("[^/]")
            i += 1
        elif c == "[":
            j = i + 1
            if j < n and pattern[j] in ("!", "^"):
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:
                regex_parts.append(re.escape(c))
                i += 1
            else:
                stuff = pattern[i + 1 : j].replace("\\", "\\\\")
                if stuff.startswith("!"):
                    stuff = "^" + stuff[1:]
                elif stuff.startswith("^"):
                    stuff = "\\" + stuff
                regex_parts.append(f"[{stuff}]")
                i = j + 1
        else:
            regex_parts.append(re.escape(c))
            i += 1

    body = "".join(regex_parts)
    if anchored:
        return re.compile(f"^{body}$")
    return re.compile(f"^(?:.*/)?{body}$")


def _load_gitignore_rules(gitignore_path: str, base_dir: str) -> list[tuple[str, re.Pattern, bool, bool]]:
    rules = []
    if not path.isfile(gitignore_path):
        return rules
    with open(gitignore_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if not line or line.lstrip().startswith("#"):
                continue
            negated = False
            if line.startswith("!"):
                negated = True
                line = line[1:]
            elif line.startswith(("\\#", "\\!")):
                line = line[1:]
            dir_only = line.endswith("/")
            if dir_only:
                line = line.rstrip("/")
            if not line:
                continue
            anchored = "/" in line
            if line.startswith("/"):
                line = line[1:]
            regex = _gitignore_pattern_to_regex(line, anchored)
            rules.append((base_dir, regex, dir_only, negated))
    return rules


def _is_ignored(full_path: str, is_dir: bool, rules: list[tuple[str, re.Pattern, bool, bool]]) -> bool:
    ignored = False
    for base_dir, regex, dir_only, negated in rules:
        if dir_only and not is_dir:
            continue
        rel_path = path.relpath(full_path, base_dir).replace(os.sep, "/")
        if rel_path.startswith(".."):
            continue
        if regex.match(rel_path):
            ignored = not negated
    return ignored


def collect_project_files(project_root: str) -> list[str]:
    project_root = os.path.expanduser(project_root)
    if not path.isdir(project_root):
        return []

    file_paths = []
    queue = [(project_root, [])]
    while queue:
        current_dir, inherited_rules = queue.pop(0)
        local_rules = _load_gitignore_rules(path.join(current_dir, ".gitignore"), current_dir)
        active_rules = inherited_rules + local_rules if local_rules else inherited_rules

        for item in os.listdir(current_dir):
            full_path = path.join(current_dir, item)
            is_dir = path.isdir(full_path)
            if is_dir and item in DEFAULT_IGNORED_DIRS:
                continue
            if _is_ignored(full_path, is_dir, active_rules):
                continue
            if is_dir:
                queue.append((full_path, active_rules))
            elif path.isfile(full_path):
                file_paths.append(full_path)

    return file_paths


def upload_project(project_name):
    print("Project " + project_name + " has not been added yet")
    readme_content = get_project_readme(project_name)
    if readme_content == "":
        print("No README found for project " + project_name)
        return
    vectorDB.add_project_readme(project_name, readme_content)

    file_paths = collect_project_files(path.join(os.getenv("PROJECT_DIR"), project_name))
    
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