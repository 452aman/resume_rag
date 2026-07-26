from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain_chroma import Chroma

load_dotenv()
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=os.getenv("GROQ_API_KEY"))

class Question(BaseModel):
    question : str


@app.post("/ask")
def ask_query(question:Question):
    query = question.question
    docs = vectorstore.similarity_search(query, k=2)
    context = ""
    for doc in docs:
        context += doc.page_content
    messages = [HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}")]
    response = llm.invoke(messages)
    return {"answer" : response.content}

    