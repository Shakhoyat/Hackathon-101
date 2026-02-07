import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    PROJECT_NAME: str = "Mofa's Kitchen Buddy"
    VERSION: str = "1.0.0"
    DESCRIPTION: str = "A backend system to manage ingredients and suggest recipes using LLM"
    
    # Database
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL", 
        "postgresql://postgres:postgres@db:5432/kitchen_buddy"
    )
    
    # Groq API
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile")
    
    # ChromaDB
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_data")
    
    # Google Cloud Vision (for OCR - stretch goal)
    GOOGLE_CLOUD_CREDENTIALS: str = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")

settings = Settings()
