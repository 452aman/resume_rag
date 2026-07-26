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
from ddgs import DDGS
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

def rag_node(state : State):
    question    = state["question"]
    memory_text = state["memory"]
    docs = vectorstore.similarity_search(question, k = 3)
    context = ""
    for doc in docs:
        context += doc.page_content
    message  = HumanMessage(content=f"User preferences:\n{memory_text}\n\nContext:\n{context}\n\nQuestion:\n{question}")
    response = llm.invoke([message])
    return {"context" : context, "answer" : response.content}


def memory_fetch_node(state : State):
    question = state["question"]
    result   = m.search(question, filters={"user_id": "aman"})
    memories = result.get("results", []) if isinstance(result, dict) else result
    memory_text = "\n".join([mem["memory"] for mem in memories if isinstance(mem, dict)])
    return {"memory": memory_text}

def web_search_node(state: State) -> dict:
    question    = state["question"]
    memory_text = state["memory"]
    with DDGS() as ddgs:
        results = list(ddgs.text(question, max_results=3))
    context  = "\n".join([r["body"] for r in results])
    message  = HumanMessage(content=f"User preferences:\n{memory_text}\n\nWeb results:\n{context}\n\nQuestion:\n{question}")
    response = llm.invoke([message])
    return {"context": context, "answer": response.content}

def writer_node(state: State) -> dict:
    answer      = state["answer"]
    memory_text = state["memory"]
    message  = HumanMessage(content=f"User preferences:\n{memory_text}\n\nFormat this answer clearly with proper structure:\n{answer}")
    response = llm.invoke([message])
    return {"answer": response.content}

def memory_save_node(state: State) -> dict:
    answer   = state["answer"]
    question = state["question"]
    m.add(f"Q: {question} | A: {answer[:150]}", user_id="aman")
    return {}

def routing_fn(state: State) -> str:        
    return state["intent"]                  
                                        
graph = StateGraph(State)

graph.add_node("memory_fetch",  memory_fetch_node)                                                                               
graph.add_node("supervisor",    supervisor_node)                
graph.add_node("rag",           rag_node)                                                                                        
graph.add_node("web_search",    web_search_node)
graph.add_node("writer",        writer_node)                                                                                     
graph.add_node("memory_save",   memory_save_node)    

graph.set_entry_point("memory_fetch")                                                                                            
graph.add_edge("memory_fetch", "supervisor")
graph.add_conditional_edges("supervisor", routing_fn, {                                                                          
    "resume" : "rag",                                           
    "general": "web_search"
})                                                                                                                               
graph.add_edge("rag",        "writer")  
graph.add_edge("web_search", "writer")                                                                                           
graph.add_edge("writer",     "memory_save")                                                                                      
graph.add_edge("memory_save", END)


app    = graph.compile(checkpointer=memory)                                                                                      
config = {"configurable": {"thread_id": "user-1"}}
                                                                                                                                
if __name__ == "__main__":
    result = app.invoke({"question": "What are Aman's skills?", "intent": "", "context": "", "answer": "", "memory": "", "messages": []}, config=config)
    print(result["answer"])
