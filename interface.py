from RAG import vectorDB
from RAG import chunking
from RAG import vectorizer
import dotenv
import os
from transformers import pipeline
dotenv.load_dotenv()

SYSTEM_PROMPT = "You are an assistant answering questions about a user's projects. Answer the user query with the context given citing the information when possible."

def runQuery(query) -> str:
    embedded_query = vectorizer.encode(query)
    project, project_path = vectorDB.select_project(embedded_query)
    print("Project: " + project + " Path: " + project_path)
    relevant_chunks = vectorDB.select_project_chunks(embedded_query, project_path)
    context = ""
    for chunk in relevant_chunks:
        context += str(chunk[1])+chunking.read_chunk(chunk[1]) + "\n"
    pipe = pipeline("text-generation", model=os.getenv("LLM_MODEL"))
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:{context}\n Query: {query}"}
    ]
    response = pipe(messages, max_new_tokens=512)
    print(response[0]['generated_text'][-1]["content"])

def main():
    chunking.run_discovery_update()
    while True:
        query = input("Query: ")
        runQuery(query)

if __name__ == "__main__":
    main()