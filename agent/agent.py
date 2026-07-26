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
import uuid



load_dotenv()  
class State(TypedDict):
    question : str
    intent : str
    context : str
    answer : str
    grade : str
    retries : int
    messages : Annotated[list, add_messages]

memory = MemorySaver()
llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=os.getenv("GROQ_API_KEY"))
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

def classify_node(state : State) -> dict:
    question = state["question"]
    query = HumanMessage(content=f"Is this question about a resume or not? Reply with one word only: resume or other. Question: {question}")
    response = llm.invoke([query])
    response = response.content.lower().strip().strip(".")
    return {"intent": response}

def search_node(state : State) -> dict:
    question = state["question"]
    docs = vectorstore.similarity_search(question, k = 3)
    context = ""
    for doc in docs:
        context += doc.page_content
    return {"context" : context}

def grade_node(state: State) -> dict:                                                                                            
    answer  = state["answer"]
    retries = state["retries"]                                                                                                   
                                                                                                                                
    if retries >= 2:
        return {"grade": "good", "retries": retries}                                                                             
                                                                
    query    = HumanMessage(content=f"Is this a good answer? Reply with one word only: good or bad. Answer: {answer}")          
    response = llm.invoke([query])
    grade    = response.content.lower().strip().strip(".")                                                                                                                                                                               
    return {"grade": grade, "retries": retries + 1}


def answer_node(state : State) -> dict:
    question = state["question"]
    context = state["context"]
    human_msg = HumanMessage(content=f"Use the following context:\n{context} to answer the query:\n{question}")
    updated_msg = state["messages"] + [human_msg]
    response = llm.invoke(updated_msg)
    answer = response.content
    ai_msg = AIMessage(content=answer)
    return {
        "answer" : answer,
        "messages" : [human_msg, ai_msg]
    }


def routing_fn(state: State) -> str:
    return state["intent"]

def reflection_fn(state: State) -> str:
    return state["grade"]

graph = StateGraph(State)
graph.add_node("classify", classify_node)
graph.add_node("search", search_node)
graph.add_node("answer", answer_node)
graph.add_node("grade", grade_node)
graph.set_entry_point("classify") 
graph.add_conditional_edges("classify", routing_fn,{
    "resume" : "search",
    "other" : "answer"
})
graph.add_edge("search", "answer")
graph.add_edge("answer", "grade")
graph.add_conditional_edges("grade", reflection_fn, {
    "good" : END,
    "bad" : "search"
})


config = {"configurable": {"thread_id" : "user-123"}}
app = graph.compile(checkpointer=memory)
for chunk, metadata in app.stream(
    {"question": "What are Aman's skills?", "intent": "", "context": "", "answer": "", "messages": [], "grade": "", "retries":0},
    config = config, stream_mode="messages"
    ):
    if chunk.content:
        print(chunk.content, end="", flush=True)

        
    
    

