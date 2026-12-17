import hashlib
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
README_HASH_KEY = "__readme__"


def compute_text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_file_hash(file_path: str) -> str:
    size = os.path.getsize(file_path)
    if size > MAX_FILE_SIZE:
        return f"oversized:{size}:{int(os.path.getmtime(file_path))}"
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def discover_projects() -> list[str]:
    project_root_dir = os.path.expanduser(os.getenv("PROJECT_DIR"))
    return sorted(
        entry
        for entry in os.listdir(project_root_dir)
        if os.path.isdir(os.path.join(project_root_dir, entry))
    )


def run_discovery_update():
    disk_projects = discover_projects()
    disk_project_set = set(disk_projects)

    # Remove DBs for projects that no longer exist on disk
    for indexed_project in vectorDB.get_project_names():
        if indexed_project not in disk_project_set:
            print(f"Removing deleted project from DB: {indexed_project}")
            vectorDB.delete_project_database(indexed_project)

    for project in disk_projects:
        sync_project(project)


def get_project_readme(project_name):
    project_path = os.path.join(os.path.expanduser(os.getenv("PROJECT_DIR")), project_name)
    if not os.path.exists(project_path) or not os.path.isdir(project_path):
        return ""
    files = os.listdir(project_path)
    readmes = sorted(f for f in files if f.startswith("README"))
    if len(readmes) == 0:
        return ""
    with open(os.path.join(project_path, readmes[0]), "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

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
    if not os.path.isfile(gitignore_path):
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
        rel_path = os.path.relpath(full_path, base_dir).replace(os.sep, "/")
        if rel_path.startswith(".."):
            continue
        if regex.match(rel_path):
            ignored = not negated
    return ignored


def collect_project_files(project_root: str) -> list[str]:
    project_root = os.path.expanduser(project_root)
    if not os.path.isdir(project_root):
        return []

    file_paths = []
    queue = [(project_root, [])]
    while queue:
        current_dir, inherited_rules = queue.pop(0)
        local_rules = _load_gitignore_rules(os.path.join(current_dir, ".gitignore"), current_dir)
        active_rules = inherited_rules + local_rules if local_rules else inherited_rules

        for item in os.listdir(current_dir):
            full_path = os.path.join(current_dir, item)
            is_dir = os.path.isdir(full_path)
            if is_dir and item in DEFAULT_IGNORED_DIRS:
                continue
            if _is_ignored(full_path, is_dir, active_rules):
                continue
            if is_dir:
                queue.append((full_path, active_rules))
            elif os.path.isfile(full_path):
                file_paths.append(full_path)

    return file_paths


def sync_project(project_name: str) -> dict[str, int]:
    readme_content = get_project_readme(project_name)
    if readme_content == "":
        return {"added": 0, "modified": 0, "deleted": 0, "readme_updated": 0}

    old_hashes = vectorDB.load_project_hashes(project_name)
    is_new_project = len(old_hashes) == 0
    db_path = vectorDB.get_project_db_path(project_name)

    readme_hash = compute_text_hash(readme_content)
    readme_changed = old_hashes.get(README_HASH_KEY) != readme_hash
    configured_selector_models = vectorizer.get_selector_model_names()
    missing_selector_models = [
        m
        for m in configured_selector_models
        if not vectorDB.has_project_readme(project_name, m)
    ]
    summary_needs_update = readme_changed or bool(missing_selector_models)

    project_root = os.path.join(os.path.expanduser(os.getenv("PROJECT_DIR")), project_name)
    file_paths = collect_project_files(project_root)

    current_file_hashes: dict[str, str] = {}
    for file_path in file_paths:
        try:
            current_file_hashes[file_path] = compute_file_hash(file_path)
        except OSError:
            continue

    old_file_hashes = {k: v for k, v in old_hashes.items() if k != README_HASH_KEY}

    added = [p for p in current_file_hashes if p not in old_file_hashes]
    modified = [
        p for p in current_file_hashes
        if p in old_file_hashes and current_file_hashes[p] != old_file_hashes[p]
    ]
    deleted = [p for p in old_file_hashes if p not in current_file_hashes]

    if not (added or modified or deleted or summary_needs_update):
        return {"added": 0, "modified": 0, "deleted": 0, "readme_updated": 0}

    # If migrating from a pre-hash DB (no hashes.json yet), clear old DB to avoid duplicate chunks
    if is_new_project and os.path.exists(db_path):
        os.remove(db_path)

    if readme_changed:
        vectorDB.add_project_readme(
            project_name,
            readme_content,
            model_names=configured_selector_models,
        )
    elif missing_selector_models:
        vectorDB.add_project_readme(
            project_name,
            readme_content,
            model_names=missing_selector_models,
        )

    to_remove = set(modified) | set(deleted)
    if to_remove:
        vectorDB.remove_embeddings_by_sources(db_path, to_remove)

    for file_path in added + modified:
        chunks = create_chunks(file_path, project_name)
        for chunk in chunks:
            document = (
                f"Project Name: {project_name}\n"
                f"File Path: {file_path}\n"
                f"Chunk Index: {chunk['metadata']['chunk_index']}\n"
                f"Offset: {chunk['metadata']['offset']}\n"
                f"Content: {chunk['page_content']}"
            )
            embedded_chunk = {
                "embedding": vectorizer.encode_document(document),
                "metadata": chunk["metadata"],
            }
            vectorDB.add_embedding(embedded_chunk, db_path)

    new_hashes = {README_HASH_KEY: readme_hash, **current_file_hashes}
    vectorDB.save_project_hashes(project_name, new_hashes)

    if is_new_project:
        print(f"Project {project_name} has been added ({len(added)} files)")
    else:
        summary_note = ""
        if readme_changed:
            summary_note = ", README updated"
        elif missing_selector_models:
            summary_note = f", selector models updated (+{len(missing_selector_models)})"
        print(
            f"Updated {project_name} "
            f"(+{len(added)} added, ~{len(modified)} modified, -{len(deleted)} deleted"
            f"{summary_note})"
        )

    return {
        "added": len(added),
        "modified": len(modified),
        "deleted": len(deleted),
        "readme_updated": int(summary_needs_update),
    }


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