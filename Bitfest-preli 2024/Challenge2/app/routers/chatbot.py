from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import List

from app.models.database import get_db
from app.models.models import Ingredient, Recipe
from app.models.schemas import ChatMessage, ChatResponse
from app.services.embedding_service import embedding_service
from app.services.groq_service import groq_service

router = APIRouter()


@router.post("/", response_model=ChatResponse)
def chat_with_kitchen_buddy(
    message: ChatMessage,
    db: Session = Depends(get_db)
):
    """
    Chat with Kitchen Buddy to get recipe recommendations.
    
    The chatbot will:
    - Understand your preferences (sweet, spicy, quick meals, etc.)
    - Search through your saved recipes
    - Recommend recipes based on available ingredients
    
    Example messages:
    - "I want something sweet today"
    - "What can I make with chicken and rice?"
    - "Suggest a quick Bengali dinner"
    """
    user_message = message.message
    
    # Extract preferences from message
    preferences = groq_service.extract_preference(user_message)
    
    # Get available ingredients from database
    ingredients = db.query(Ingredient).filter(Ingredient.quantity > 0).all()
    available_ingredients = [ing.name for ing in ingredients]
    
    # Search for relevant recipes using ChromaDB
    relevant_recipes = embedding_service.search_recipes(
        query=user_message,
        n_results=5,
        taste_filter=preferences.get("taste"),
        cuisine_filter=preferences.get("cuisine")
    )
    
    # Get LLM response
    llm_response = groq_service.get_chat_response(
        user_message=user_message,
        available_ingredients=available_ingredients,
        relevant_recipes=relevant_recipes
    )
    
    # Extract suggested recipe names from results
    suggested_recipes = [r.get("metadata", {}).get("name", "") for r in relevant_recipes if r.get("metadata")]
    suggested_recipes = [name for name in suggested_recipes if name]  # Filter empty names
    
    return ChatResponse(
        response=llm_response,
        suggested_recipes=suggested_recipes[:3],
        available_ingredients_used=available_ingredients[:10]  # Limit to avoid huge response
    )


@router.get("/status")
def get_chatbot_status(db: Session = Depends(get_db)):
    """
    Get the current status of the chatbot service.
    
    Returns:
    - LLM service availability
    - Number of recipes in vector store
    - Number of ingredients available
    """
    ingredients_count = db.query(Ingredient).filter(Ingredient.quantity > 0).count()
    recipes_count = embedding_service.get_recipe_count()
    
    return {
        "llm_available": groq_service.is_available(),
        "llm_model": groq_service.model if groq_service.is_available() else None,
        "recipes_indexed": recipes_count,
        "ingredients_available": ingredients_count,
        "status": "ready" if groq_service.is_available() and recipes_count > 0 else "limited"
    }


@router.post("/suggest-by-ingredients", response_model=ChatResponse)
def suggest_recipes_by_ingredients(
    db: Session = Depends(get_db)
):
    """
    Get recipe suggestions based solely on available ingredients.
    
    This endpoint doesn't require any message - it automatically checks
    what ingredients are available and suggests matching recipes.
    """
    # Get available ingredients
    ingredients = db.query(Ingredient).filter(Ingredient.quantity > 0).all()
    available_ingredients = [ing.name for ing in ingredients]
    
    if not available_ingredients:
        return ChatResponse(
            response="Your kitchen seems empty! Add some ingredients first using POST /ingredients",
            suggested_recipes=[],
            available_ingredients_used=[]
        )
    
    # Create a query from ingredients
    ingredient_query = f"recipes using {', '.join(available_ingredients[:5])}"
    
    # Search for matching recipes
    relevant_recipes = embedding_service.search_recipes(
        query=ingredient_query,
        n_results=5
    )
    
    if not relevant_recipes:
        return ChatResponse(
            response="No matching recipes found. Try adding more recipes to your favorites!",
            suggested_recipes=[],
            available_ingredients_used=available_ingredients
        )
    
    # Get LLM response
    llm_response = groq_service.get_chat_response(
        user_message="What can I cook with my available ingredients?",
        available_ingredients=available_ingredients,
        relevant_recipes=relevant_recipes
    )
    
    suggested_recipes = [r.get("metadata", {}).get("name", "") for r in relevant_recipes if r.get("metadata")]
    
    return ChatResponse(
        response=llm_response,
        suggested_recipes=suggested_recipes[:3],
        available_ingredients_used=available_ingredients[:10]
    )
