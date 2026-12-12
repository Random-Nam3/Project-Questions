from RAG import vectorDB
from RAG import chunking
from RAG import vectorizer
import dotenv
import os
from transformers import pipeline
dotenv.load_dotenv()


def runQuery(query) -> str:
    embedded_query = vectorizer.encode(query)
    relevant_chunks = vectorDB.get_similar_chunks(embedded_query, top_k=5)
    context = ""
    for chunk in relevant_chunks:
        context += str(chunk[1])+chunking.read_chunk(chunk[1]) + "\n"
    pipe = pipeline("text-generation", model=os.getenv("LLM_MODEL"))
    messages = [
        {"role": "system", "content": "You are an assistant answering questions about a user's projects. Answer the user query with the context given citing the information when possible."},
        {"role": "user", "content": f"Context:{context}\n Query: {query}"}
    ]
    response = pipe(messages, max_new_tokens=512)
    print(response[0]['generated_text'][-1]["content"])

runQuery("What are the supported cloud providers?")