"""
Banglish to Bengali Transliteration API
FastAPI server for inference using trained mT5 model
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import torch
from transformers import MT5ForConditionalGeneration, MT5Tokenizer
import os
import logging
from contextlib import asynccontextmanager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model and tokenizer
model = None
tokenizer = None
device = None

# Configuration
MODEL_PATH = os.getenv("MODEL_PATH", "./model")
MAX_INPUT_LENGTH = 128
MAX_TARGET_LENGTH = 128


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup"""
    global model, tokenizer, device
    
    logger.info("Loading model...")
    
    # Check if model exists locally
    if os.path.exists(MODEL_PATH):
        model_path = MODEL_PATH
    else:
        # Use HuggingFace model (fallback or if pushed to hub)
        model_path = os.getenv("HF_MODEL_ID", "google/mt5-small")
        logger.warning(f"Local model not found, using {model_path}")
    
    try:
        tokenizer = MT5Tokenizer.from_pretrained(model_path)
        model = MT5ForConditionalGeneration.from_pretrained(model_path)
        
        # Set device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        model.eval()
        
        logger.info(f"Model loaded successfully on {device}")
        logger.info(f"Model parameters: {model.num_parameters():,}")
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise
    
    yield
    
    # Cleanup
    logger.info("Shutting down...")


# Create FastAPI app
app = FastAPI(
    title="Banglish to Bengali Transliterator",
    description="API for transliterating Banglish (romanized Bengali) text to Bengali script using mT5",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Pydantic models
class TransliterationRequest(BaseModel):
    """Single text transliteration request"""
    text: str = Field(..., min_length=1, max_length=500, description="Banglish text to transliterate")
    num_beams: Optional[int] = Field(5, ge=1, le=10, description="Number of beams for beam search")
    
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "text": "ami tomake bhalobashi",
                    "num_beams": 5
                }
            ]
        }
    }


class TransliterationResponse(BaseModel):
    """Transliteration response"""
    input: str = Field(..., description="Original Banglish input")
    output: str = Field(..., description="Transliterated Bengali text")
    

class BatchTransliterationRequest(BaseModel):
    """Batch transliteration request"""
    texts: List[str] = Field(..., min_length=1, max_length=50, description="List of Banglish texts")
    num_beams: Optional[int] = Field(5, ge=1, le=10, description="Number of beams for beam search")


class BatchTransliterationResponse(BaseModel):
    """Batch transliteration response"""
    results: List[TransliterationResponse]
    count: int


def transliterate_text(text: str, num_beams: int = 5) -> str:
    """
    Transliterate Banglish text to Bengali
    
    Args:
        text: Banglish input text
        num_beams: Number of beams for beam search
        
    Returns:
        Bengali transliterated text
    """
    if model is None or tokenizer is None:
        raise RuntimeError("Model not loaded")
    
    # Add task prefix
    input_text = f"transliterate Banglish to Bengali: {text}"
    
    # Tokenize
    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
        padding=True
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=MAX_TARGET_LENGTH,
            num_beams=num_beams,
            early_stopping=True,
            no_repeat_ngram_size=2,
            do_sample=False
        )
    
    # Decode
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return result.strip()


# API Endpoints
@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Banglish to Bengali Transliterator API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": device
    }


@app.post("/transliterate", response_model=TransliterationResponse)
async def transliterate(request: TransliterationRequest):
    """
    Transliterate a single Banglish text to Bengali
    
    - **text**: Banglish text to transliterate
    - **num_beams**: Number of beams for beam search (default: 5)
    """
    try:
        output = transliterate_text(request.text, request.num_beams)
        return TransliterationResponse(
            input=request.text,
            output=output
        )
    except Exception as e:
        logger.error(f"Transliteration error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/transliterate/batch", response_model=BatchTransliterationResponse)
async def transliterate_batch(request: BatchTransliterationRequest):
    """
    Transliterate multiple Banglish texts to Bengali
    
    - **texts**: List of Banglish texts to transliterate
    - **num_beams**: Number of beams for beam search (default: 5)
    """
    try:
        results = []
        for text in request.texts:
            output = transliterate_text(text, request.num_beams)
            results.append(TransliterationResponse(
                input=text,
                output=output
            ))
        
        return BatchTransliterationResponse(
            results=results,
            count=len(results)
        )
    except Exception as e:
        logger.error(f"Batch transliteration error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/examples")
async def get_examples():
    """Get example transliterations"""
    examples = [
        {"banglish": "ami tomake bhalobashi", "bengali": "আমি তোমাকে ভালোবাসি"},
        {"banglish": "tumi kemon acho", "bengali": "তুমি কেমন আছো"},
        {"banglish": "amar naam Rahim", "bengali": "আমার নাম রহিম"},
        {"banglish": "bangladesh amar desh", "bengali": "বাংলাদেশ আমার দেশ"},
        {"banglish": "shubho noboborsho", "bengali": "শুভ নববর্ষ"},
    ]
    return {"examples": examples}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
