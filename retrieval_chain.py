from langchain_huggingface import HuggingFaceEmbeddings                                                                          
from langchain_chroma import Chroma                                                                                              
from langchain_groq import ChatGroq                                                                                              
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain                                                                              
from langchain.chains.combine_documents import create_stuff_documents_chain
import os                                                                                                                        
from dotenv import load_dotenv

load_dotenv()
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=os.getenv("GROQ_API_KEY"))

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer using this context:\n{context}"),                                                                
    ("human", "{input}"),                                               
])

doc_chain = create_stuff_documents_chain(llm, prompt)
chain = create_retrieval_chain(retriever, doc_chain)

question = input("Ask about resume: ")                                                                                           
response = chain.invoke({"input": question})                                                                                     
print(response["answer"])