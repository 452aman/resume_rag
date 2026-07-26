from typing import TypedDict, Annotated
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq                                                                                              
import os                                                                                                                        
from dotenv import load_dotenv          
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from mem0 import Memory
import uuid

load_dotenv()

class State(TypedDict):
    question : str
    intent : str
    context : str
    answer : str
    memory : str
    messages : Annotated[list, add_messages]


memory = MemorySaver()
mem0_config = {                                                                                                                  
    "embedder": {
        "provider": "huggingface",                                                                                               
        "config": {                                                                                                            
            "model": "multi-qa-MiniLM-L6-cos-v1"
        }
    },                                                                                                                           
    "llm": {
        "provider": "groq",                                                                                                      
        "config": {                                                                                                            
            "model": "llama-3.3-70b-versatile",
            "api_key": os.getenv("GROQ_API_KEY")
        }                                                                                                                        
    },
    "vector_store": {
        "provider": "chroma",
        "config": {
            "collection_name": "mem0_memories",
            "path": "./mem0_db"
        }
    }
}
m = Memory.from_config(mem0_config)
llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=os.getenv("GROQ_API_KEY"))
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

def supervisor_node(state: State):                                                                                               
    question = state["question"]                                                                                                 
    resume_keywords = ["skills", "experience", "education", "projects",                                                          
                        "work", "background", "aman", "intern", "career",                                                       
                        "qualification", "resume", "job"]
    intent = "resume" if any(kw in question.lower() for kw in resume_keywords) else "general"                                    
    return {"intent": intent}

def resume_node(state : State):
    question    = state["question"]
    memory_text = state["memory"]
    docs = vectorstore.similarity_search(question, k = 3)
    context = ""
    for doc in docs:
        context += doc.page_content
    message  = HumanMessage(content=f"User preferences:\n{memory_text}\n\nContext:\n{context}\n\nQuestion:\n{question}")
    response = llm.invoke([message])
    return {"context" : context, "answer" : response.content}


def general_node(state : State):
    question    = state["question"]
    memory_text = state["memory"]
    message  = HumanMessage(content=f"User preferences:\n{memory_text}\n\nQuestion:\n{question}")
    response = llm.invoke([message])
    return {"answer" : response.content}

def memory_fetch_node(state : State):
    question = state["question"]
    result   = m.search(question, filters={"user_id": "aman"})
    memories = result.get("results", []) if isinstance(result, dict) else result
    memory_text = "\n".join([mem["memory"] for mem in memories if isinstance(mem, dict)])
    return {"memory": memory_text}


def routing_fn(state: State) -> str:
    return state["intent"]

graph = StateGraph(State)
graph.add_node("supervisor", supervisor_node)
graph.add_node("resume", resume_node)
graph.add_node("general", general_node)
graph.add_node("memory_fetch", memory_fetch_node)
graph.set_entry_point("memory_fetch")
graph.add_edge("memory_fetch", "supervisor")
graph.add_conditional_edges("supervisor", routing_fn, {
    "resume": "resume",
    "general": "general"
})
graph.add_edge("resume", END)
graph.add_edge("general", END)


app = graph.compile(checkpointer=memory)
config = {"configurable": {"thread_id": "user-1"}}


m.add("Always respond in bullet points", user_id="aman")
result = app.invoke({"question": "What are Aman's skills?", "intent": "", "context": "", "answer": "", "memory": "", "messages": []},
config=config)
print(result["answer"])