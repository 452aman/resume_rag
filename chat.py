from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=os.getenv("GROQ_API_KEY"))

chat_history = []
template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Use this context:\n{context}"),
    ("placeholder", "{chat_history}"),
    ("human", "{question}"),
])

while True:
    query = input("You: ")
    if query == "exit":
        break
    docs = vectorstore.similarity_search(query, k=3)
    context = ""
    for doc in docs:
        context += doc.page_content
    messages = template.format_messages(
        context = context,
        chat_history = chat_history,
        question = query
    )
    response = llm.invoke(messages)
    print("AI:", response.content)
    chat_history.append(HumanMessage(content=query))
    chat_history.append(AIMessage(content=response.content))
