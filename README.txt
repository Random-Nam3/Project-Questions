This project will implement a basic reasoning model accessible via command line,
which allows me to ask questions about projects in my project folder on my PC.
It will run a basic local model (e.g. Llama), with RAG which I will implement for the projects themselves.

Currently it is accessbible by typing the command "question" into a terminal, which will bring up the chat.

Future additions include:
 - Updates and additions to projects are updated in the vectorDB.
 - Ensure the README is added as context to the model responses.
 - Potentially pass the query through the LLM initially to get a more accurate vector DB query for the question.