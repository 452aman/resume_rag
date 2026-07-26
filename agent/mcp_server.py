from mcp.server.fastmcp import FastMCP
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

mcp = FastMCP("resume-server")

embeddings  = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="../chroma_db", embedding_function=embeddings)

@mcp.tool()
def search_resume(query: str) -> str:
    """Search Aman's resume for relevant information."""
    docs    = vectorstore.similarity_search(query, k=3)
    results = "\n".join([doc.page_content for doc in docs])
    return results

@mcp.tool()
def get_skills() -> str:
    """Get Aman's key technical skills directly."""
    return "Python, LangChain, LangGraph, FastAPI, React, ChromaDB, Groq, HuggingFace, Flask, PostgreSQL"

if __name__ == "__main__":
    mcp.run(transport="stdio")

