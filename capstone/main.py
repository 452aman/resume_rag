from fastapi import FastAPI                                     
from fastapi.middleware.cors import CORSMiddleware                                                                               
from fastapi.responses import StreamingResponse                                                                                  
from pydantic import BaseModel
from capstone.agent import app
import uuid

fastapi_app = FastAPI()                     
fastapi_app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])                        
                                            
class Question(BaseModel):                                                                                                       
    question: str                                               
                                                                                                                                
@fastapi_app.post("/ask")                                       
def ask(q: Question):    
    session_config = {"configurable": {"thread_id": str(uuid.uuid4())}}                                                                                                        
    def stream():                                               
        for chunk, metadata in app.stream(
            {"question": q.question, "intent": "", "context": "", "answer": "", "memory": "", "messages": []},
            config=session_config,                                                                                                       
            stream_mode="messages"          
        ):                                                                                                                       
            if chunk.content:                                   
                yield f"data: {chunk.content}\n\n"                                                                               
    return StreamingResponse(stream(), media_type="text/event-stream")
