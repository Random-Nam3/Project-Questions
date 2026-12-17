import argparse
import os
import dotenv
from RAG import chunking
from RAG import vectorDB
from RAG import vectorizer

dotenv.load_dotenv()

SYSTEM_PROMPT = (
    "You are an assistant answering questions about a user's projects. "
    "Answer the user query with the context given citing the information when possible."
)

NO_CONSENSUS_SYSTEM_PROMPT = (
    "You are an assistant helping a user ask questions about their local projects. "
    "Project selection could not confidently identify a single project for the user's "
    "question, so no project files were retrieved. Do not guess or invent details about "
    "any project. Briefly explain that the question was ambiguous and ask the user to "
    "clarify which project they mean."
)

_pipe = None


def get_llm():
    global _pipe
    if _pipe is None:
        from transformers import pipeline

        _pipe = pipeline("text-generation", model=os.getenv("LLM_MODEL"))
    return _pipe


def build_no_consensus_messages(
    query: str, selection: vectorDB.ProjectSelectionResult
) -> list[dict[str, str]]:
    candidates_str = ", ".join(selection.candidates)
    if selection.status == "tie":
        user_content = (
            f"The project selection models ended in a tie between these candidate projects: {candidates_str}.\n"
            f"User Query: {query}\n"
            "Ask the user to clarify which of these projects they are asking about."
        )
    else:
        user_content = (
            "None of the project selection models matched a project strongly enough to cast a vote.\n"
            f"Available indexed projects: {candidates_str}.\n"
            f"User Query: {query}\n"
            "Let the user know no single project matched clearly and ask them to specify which project they are asking about or provide more detail."
        )
    return [
        {"role": "system", "content": NO_CONSENSUS_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def format_selection_debug(selection: vectorDB.ProjectSelectionResult) -> str:
    lines = [
        f"[Consensus] status={selection.status} | selected={selection.project_name} | "
        f"votes={selection.votes} | cast={selection.total_votes_cast:g}/{selection.panel_size}"
    ]
    for model_name, info in selection.per_model.items():
        status_tag = "ABSTAIN" if info["abstained"] else f"VOTE={info['top1']}"
        lines.append(
            f"  - {model_name}: {status_tag} (top1={info['top1']}, scaled_margin={info['scaled_margin']:.3f})"
        )
    return "\n".join(lines)


def runQuery(query: str, debug: bool = False) -> str:
    selector_models = vectorizer.get_selector_model_names()
    query_embeddings = vectorizer.encode_query_multi(query, model_names=selector_models)
    selection = vectorDB.select_project_consensus(
        query, query_embeddings=query_embeddings
    )

    if debug:
        print(format_selection_debug(selection))

    if selection.status == "no_projects":
        message = "No indexed projects found. Add a project with a README and try again."
        print(message)
        return message

    if selection.status in ("tie", "all_abstained"):
        messages = build_no_consensus_messages(query, selection)
        pipe = get_llm()
        response = pipe(messages, max_new_tokens=256)
        answer = response[0]["generated_text"][-1]["content"]
        print(answer)
        return answer

    chunk_model = vectorizer.get_default_model_name()
    chunk_query_embedding = query_embeddings.get(chunk_model)
    if chunk_query_embedding is None:
        chunk_query_embedding = vectorizer.encode_query(query, model_name=chunk_model)

    relevant_chunks = vectorDB.select_project_chunks(
        chunk_query_embedding, selection.project_db_path
    )
    context = ""
    for i, chunk in enumerate(relevant_chunks):
        print(chunk)
        chunk_content = (
            f"Context Chunk {i}: File: {chunk[1]['source']}\n "
            f"Content: {chunking.read_chunk(chunk[1])}\n"
        )
        context += chunk_content

    pipe = get_llm()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:{context}\n Query: {query}"},
    ]
    response = pipe(messages, max_new_tokens=512)
    answer = response[0]["generated_text"][-1]["content"]
    print(answer)
    return answer


def main():
    parser = argparse.ArgumentParser(description="Ask questions about your local projects.")
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Delete all stored vector databases and exit.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print per-model consensus voting details for each query.",
    )
    args = parser.parse_args()

    if args.clear:
        vectorDB.delete_all_databases()
        return

    chunking.run_discovery_update()
    while True:
        query = input("Query: ")
        runQuery(query, debug=args.debug)


if __name__ == "__main__":
    main()
