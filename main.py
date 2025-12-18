


import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from rag_system import create_default_rag
rag_system = create_default_rag()
app = FastAPI(
    title="Adebisi's RAG Portfolio API",
    description="SIMPLIFIED API - No memory modules",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8001", "http://127.0.0.1:8001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
rag_system = None
class ChatMessage(BaseModel):
    message: str
class ChatResponse(BaseModel):
    response: str
    sources: List[str]
class SystemStatus(BaseModel):
    status: str
    pdf_loaded: bool
    vector_db_ready: bool
    llm_connected: bool
    total_chunks: int

from contextlib import asynccontextmanager
@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_system
    try:
        rag_system = create_default_rag()
        print("\n" + "="*60)
        print("Adebisi RAG SYSTEM STARTED (Simplified)")
        print("="*60)
        print("Working with:", rag_system.get_system_status())
        yield
    finally:
        print("Shutting down RAG system...")
app = FastAPI(
    title="Adebisi's RAG Portfolio API",
    description="SIMPLIFIED API - No memory modules",
    version="2.0.0",
    lifespan=lifespan
)
@app.get("/")
async def root():
    return {
        "message": "Adebisi Simplified RAG API",
        "version": "2.0.0",
        "note": "No memory modules - Simple & Reliable",
        "endpoints": {
            "chat": "POST /api/chat",
            "status": "GET /api/status",
            "upload": "POST /api/upload-pdf",
            "profile": "GET /api/profile"
        }
    }
@app.get("/api/status")
async def get_status():
    """Get system status"""
    if not rag_system:
        return SystemStatus(
            status="offline",
            pdf_loaded=False,
            vector_db_ready=False,
            llm_connected=False,
            total_chunks=0
        )
    status = rag_system.get_system_status()
    return SystemStatus(
        status="online",
        pdf_loaded=status["pdf_loaded"],
        vector_db_ready=status["vector_db_ready"],
        llm_connected=status["llm_connected"],
        total_chunks=status["total_chunks"]
    )
@app.post("/api/chat", response_model=ChatResponse)
async def chat(message: ChatMessage):
    """Handle chat messages - SIMPLIFIED"""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    try:
        response, sources = rag_system.get_response(message.message)
        return ChatResponse(response=response, sources=sources)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")
@app.post("/api/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload and process a new PDF"""
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files allowed")
    try:
        temp_path = f"temp_{file.filename}"
        content = await file.read()
        with open(temp_path, "wb") as f:
            f.write(content)
        global rag_system
        if rag_system is None:
            rag_system = AdebisiRAGSystem()
        chunks_created = rag_system.process_pdf(temp_path)
        os.remove(temp_path)
        return {
            "success": True,
            "message": f"PDF processed: {file.filename}",
            "chunks_created": chunks_created
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")
@app.get("/api/profile")
async def get_profile():
    """Get Odefemi adebisi adebola profile"""
    return {
        "name":"Odefemi adebisi adebola",
        "nickname":"Adebisi",
        "title": "AI Developer",
        "company": "Nigeria Communications Commission (NCC)",
        "contact": {
            "email": "Ayomikundebolaodefemi@gmail.com",
            "linkedin": "https://linkedin.com/in/adebisi-odefemi-1a85b0382",
            "github": "https://github.com/adebolaadebisi",
            "portfolio": "https://github.com/adebolaadebisi/portfolio"
        }
    }
@app.get("/api/test")
async def test_endpoint():
    """Test endpoint to verify API is working"""
    return {
        "status": "ok",
        "message": "API is running!",
        "rag_system_ready": rag_system is not None
    }
if __name__ == "__main__":
    import uvicorn
    print("\nStarting FastAPI server...")
    print(" API will be available at: http://localhost:8001")
    print(" API Docs at: http://localhost:8001/docs")
    uvicorn.run(app, host="127.0.0.1", port=8001)







