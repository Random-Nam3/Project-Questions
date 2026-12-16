import argparse
from RAG import vectorDB
from RAG import chunking
from RAG import vectorizer
import dotenv
import os

dotenv.load_dotenv()

SYSTEM_PROMPT = "You are an assistant answering questions about a user's projects. Answer the user query with the context given citing the information when possible."

_pipe = None


def get_llm():
    global _pipe
    if _pipe is None:
        from transformers import pipeline

        _pipe = pipeline("text-generation", model=os.getenv("LLM_MODEL"))
    return _pipe


def runQuery(query) -> str:
    embedded_query = vectorizer.encode_query(query)
    project, project_path = vectorDB.select_project(embedded_query)
    relevant_chunks = vectorDB.select_project_chunks(embedded_query, project_path)
    context = ""
    for i, chunk in enumerate(relevant_chunks):
        print(chunk)
        chunk_content = f"Context Chunk {i}: File: {chunk[1]['source']}\n Content: {chunking.read_chunk(chunk[1])}\n"
        context += chunk_content
    pipe = get_llm()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:{context}\n Query: {query}"}
    ]
    response = pipe(messages, max_new_tokens=512)
    print(response[0]['generated_text'][-1]["content"])

def main():
    parser = argparse.ArgumentParser(description="Ask questions about your local projects.")
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Delete all stored vector databases and exit.",
    )
    args = parser.parse_args()

    if args.clear:
        vectorDB.delete_all_databases()
        return

    chunking.run_discovery_update()
    while True:
        query = input("Query: ")
        runQuery(query)

if __name__ == "__main__":
    main()