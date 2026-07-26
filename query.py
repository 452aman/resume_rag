from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import os
from dotenv import load_dotenv


load_dotenv()
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

query = input("Ask about resume: ")
docs = vectorstore.similarity_search(query, k=2)

context = ""
for doc in docs:
    context += doc.page_content

llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=os.getenv("GROQ_API_KEY"))
messages = [HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}")]
response = llm.invoke(messages)
print(response.content)



