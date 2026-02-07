from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.config import settings
from app.models.database import init_db
from app.routers import ingredients, recipes, chatbot


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database and services on startup"""
    init_db()
    yield
    # Cleanup on shutdown (if needed)


app = FastAPI(
    title=settings.PROJECT_NAME,
    description=settings.DESCRIPTION,
    version=settings.VERSION,
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(ingredients.router, prefix="/ingredients", tags=["Ingredients"])
app.include_router(recipes.router, prefix="/recipes", tags=["Recipes"])
app.include_router(chatbot.router, prefix="/chat", tags=["Chatbot"])


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint - API health check"""
    return {
        "message": "Welcome to Mofa's Kitchen Buddy API!",
        "version": settings.VERSION,
        "docs": "/docs",
        "endpoints": {
            "ingredients": "/ingredients",
            "recipes": "/recipes",
            "chat": "/chat"
        }
    }


@app.get("/health", tags=["Root"])
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}
