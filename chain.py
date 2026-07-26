from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage,AIMessage
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_community.document_loaders import PyPDFLoader
import os
from dotenv import load_dotenv

load_dotenv()


llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=os.getenv("GROQ_API_KEY"))
parser = JsonOutputParser()
loader = PyPDFLoader("/Users/amanparmar/Desktop/resume/Aman_Kumar_Resume_Full.pdf")
pages = loader.load()
resume_text = ""
for page in pages:
    resume_text += page.page_content

template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Use this context:\n{context}"),
    ("placeholder", "{chat_history}"),
    ("human", "{question}"),
])

chain = template|llm|parser
chat_history = []

while True:                                                                                                                      
    query = input("You: ")                                      
    result = chain.invoke({
        "context": resume_text,             
        "chat_history": chat_history,   
        "question": query
    })                                                                                                                           
    print("AI:", result)
    chat_history.append(HumanMessage(content=query))                                                                             
    chat_history.append(AIMessage(content=result))
