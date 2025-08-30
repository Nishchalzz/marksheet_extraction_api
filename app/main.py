from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn
import os

from app.services.llm_service import LLMService
from app.core.config import settings
from app.utils.file_validator import validate_file

app = FastAPI(title="Marksheet Extraction API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

llm_service = LLMService()

if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def home():
    from fastapi.responses import FileResponse
    if os.path.exists("static/index.html"):
        return FileResponse("static/index.html")
    return {"message": "Marksheet Extraction API"}

@app.post("/extract")
async def extract_marksheet(file: UploadFile = File(...)):
    await validate_file(file)
    file_content = await file.read()
    
    if llm_service.provider != "gemini":
        raise HTTPException(status_code=400, detail="Gemini provider required")
    
    file_ext = file.filename.lower().split('.')[-1]
    if file_ext not in ['jpg', 'jpeg', 'png']:
        raise HTTPException(status_code=400, detail="Only JPG and PNG files supported")
    
    result = await llm_service.extract_from_image_directly(file_content)
    
    return {
        "success": True,
        "data": result["data"],
        "confidence_scores": result["confidence_scores"],
        "message": "Extraction completed",
        "metadata": {
            "extraction_method": "gemini_vision",
            "llm_provider": settings.LLM_PROVIDER
        }
    }

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/schema")
async def schema():
    return {
        "type": "object",
        "properties": {
            "success": {"type": "boolean"},
            "data": {"type": "object"},
            "confidence_scores": {"type": "object"},
            "message": {"type": "string"}
        }
    }

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8001)),
        reload=True
    )