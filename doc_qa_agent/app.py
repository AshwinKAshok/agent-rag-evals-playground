"""Ask questions about a document.   Usage: python app.py my_document.pdf"""
import os
import sys

import pypdf
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()  # reads Azure settings from the .env file next to this script

base_url = os.environ["AZURE_OPENAI_BASE_URL"]
azure_key = os.environ["AZURE_OPENAI_API_KEY"]

MODEL = ChatOpenAI(
    model=os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT"],
    base_url=base_url,
    api_key=azure_key,
    use_responses_api=True,
    reasoning={"effort": "none"},
)
embeddings = OpenAIEmbeddings(
    model=os.environ["AZURE_OPENAI_EMBEDDING_DEPLOYMENT"],
    base_url=base_url,
    api_key=azure_key,
)


# 1. LOAD: read the file into Document objects (a PDF gives one per page)
def load_file(path):
    if path.lower().endswith(".pdf"):
        reader = pypdf.PdfReader(path)
        return [
            Document(page_content=page.extract_text() or "", metadata={"page": i})
            for i, page in enumerate(reader.pages)
        ]
    return [Document(page_content=open(path, encoding="utf-8").read())]


pages = load_file(sys.argv[1])

# 2. SPLIT: cut the pages into small overlapping chunks (try 1000/200 for long documents)
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = splitter.split_documents(pages)

# 3. EMBED + STORE: turn each chunk into a vector and keep it in memory
store = InMemoryVectorStore(embeddings)
store.add_documents(chunks)


# 4. TOOL: the one thing the agent can do, which is search the document
@tool
def search_document(query: str) -> str:
    """Search the document and return the passages most related to the query."""
    print(f"  (searching for: {query})")
    found = store.similarity_search(query, k=3)
    return "\n\n".join(
        f"[page {doc.metadata['page'] + 1}] {doc.page_content}"
        if "page" in doc.metadata
        else doc.page_content
        for doc in found
    )


# 5. AGENT: a chat model that decides when to call the tool, plus memory
agent = create_agent(
    model=MODEL,
    tools=[search_document],
    system_prompt=(
        "You answer questions about one document. "
        "Always call search_document before answering. "
        "Use only what it returns and mention the page when there is one. "
        "If the answer is not in the results, say you could not find it."
    ),
    checkpointer=InMemorySaver(),
)

# 6. CHAT LOOP: the same thread_id lets the agent remember earlier questions
config = {"configurable": {"thread_id": "chat-1"}}
print(f"Loaded {len(pages)} page(s) as {len(chunks)} chunks. Type a question, or 'quit'.")
while True:
    question = input("\nYou: ").strip()
    if question.lower() in {"", "quit", "exit"}:
        break
    result = agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
    print("Agent:", result["messages"][-1].text)
