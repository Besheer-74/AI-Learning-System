from fastapi import FastAPI
from app.core.config import settings
app = FastAPI(
    title=settings.APP_NAME,
    debug=settings.DEBUG,
    version="0.1.0",

)
@app.get("/")
def root():
    return{
        "service": settings.APP_NAME,             
        "status": "running",                       
        "llm_model": settings.LLM_MODEL,          
        "embedding_model": settings.EMBEDDING_MODEL,
    }
@app.get("/health")
def health_check():
   
    return {"status": "ok"}