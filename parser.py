from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_community.document_loaders import PyPDFLoader
import os
from dotenv import load_dotenv

load_dotenv()


llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=os.getenv("GROQ_API_KEY"))
parser = JsonOutputParser()
loader = PyPDFLoader("/Users/amanparmar/Desktop/resume/Aman_Kumar_Resume_Full.pdf")
pages = loader.load()                                                                                                            
resume_text = " ".join([page.page_content for page in pages])

prompt = f"""
Analyze this resume and return a json with these fields:
- name: full name                                                                                                           
- skills: list of technical skills                                                                                          
- experience: list of job titles                                                                                            
- education: highest degree and institution
Resume:
{resume_text}
{parser.get_format_instructions()}
"""
response = llm.invoke([HumanMessage(content=prompt)])
result = parser.parse(response.content)
print(result)