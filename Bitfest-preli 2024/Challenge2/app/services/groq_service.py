import os
from groq import Groq
from typing import List, Dict, Optional

from app.config import settings


class GroqService:
    """Service for interacting with Groq LLM API"""
    
    def __init__(self):
        self.client = None
        self.model = settings.GROQ_MODEL
        self._initialize()
    
    def _initialize(self):
        """Initialize Groq client"""
        if settings.GROQ_API_KEY:
            self.client = Groq(api_key=settings.GROQ_API_KEY)
    
    def is_available(self) -> bool:
        """Check if Groq service is configured"""
        return self.client is not None
    
    def create_recipe_prompt(
        self,
        user_message: str,
        available_ingredients: List[str],
        relevant_recipes: List[Dict]
    ) -> str:
        """Create a prompt for recipe recommendation"""
        
        # Format available ingredients
        ingredients_text = ", ".join(available_ingredients) if available_ingredients else "No ingredients specified"
        
        # Format relevant recipes
        recipes_text = ""
        if relevant_recipes:
            for i, recipe in enumerate(relevant_recipes, 1):
                recipes_text += f"\n{i}. {recipe.get('document', 'Unknown recipe')}"
        else:
            recipes_text = "\nNo matching recipes found in the database."
        
        prompt = f"""You are Mofa's Kitchen Buddy, a helpful cooking assistant. Your job is to suggest recipes based on:
1. The user's current request/preference
2. Available ingredients in their kitchen
3. Their saved favorite recipes

AVAILABLE INGREDIENTS IN KITCHEN:
{ingredients_text}

RELEVANT RECIPES FROM FAVORITES:
{recipes_text}

USER'S REQUEST: {user_message}

INSTRUCTIONS:
- Recommend recipes that can be made with the available ingredients
- If exact ingredients aren't available, suggest close alternatives
- Be friendly and helpful
- If the user wants something specific (sweet, spicy, quick, etc.), prioritize those
- Always mention which ingredients from their kitchen would be used
- Keep responses concise but informative

Your response:"""
        
        return prompt
    
    def get_chat_response(
        self,
        user_message: str,
        available_ingredients: List[str],
        relevant_recipes: List[Dict]
    ) -> str:
        """Get a chat response from Groq LLM"""
        
        if not self.is_available():
            return "⚠️ LLM service not configured. Please set GROQ_API_KEY in environment variables."
        
        prompt = self.create_recipe_prompt(user_message, available_ingredients, relevant_recipes)
        
        try:
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful cooking assistant named Kitchen Buddy. You help users find recipes based on their available ingredients and preferences."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                model=self.model,
                temperature=0.7,
                max_tokens=1024,
            )
            
            return chat_completion.choices[0].message.content
            
        except Exception as e:
            return f"Error getting response from LLM: {str(e)}"
    
    def extract_preference(self, user_message: str) -> Dict[str, Optional[str]]:
        """Extract taste/cuisine preferences from user message"""
        message_lower = user_message.lower()
        
        # Taste preferences
        taste_keywords = {
            "sweet": ["sweet", "dessert", "sugary", "mithai"],
            "spicy": ["spicy", "hot", "chili", "mirchi"],
            "savory": ["savory", "salty", "umami"],
            "sour": ["sour", "tangy", "tamarind"],
        }
        
        # Cuisine preferences
        cuisine_keywords = {
            "bengali": ["bengali", "bangla", "bangladeshi"],
            "indian": ["indian", "desi", "curry"],
            "chinese": ["chinese", "asian", "stir fry"],
            "italian": ["italian", "pasta", "pizza"],
            "mexican": ["mexican", "taco", "burrito"],
        }
        
        detected_taste = None
        detected_cuisine = None
        
        for taste, keywords in taste_keywords.items():
            if any(kw in message_lower for kw in keywords):
                detected_taste = taste
                break
        
        for cuisine, keywords in cuisine_keywords.items():
            if any(kw in message_lower for kw in keywords):
                detected_cuisine = cuisine
                break
        
        return {
            "taste": detected_taste,
            "cuisine": detected_cuisine
        }


# Lazy singleton instance
_groq_service = None


def get_groq_service() -> GroqService:
    """Get or create the singleton GroqService instance"""
    global _groq_service
    if _groq_service is None:
        _groq_service = GroqService()
    return _groq_service


class _LazyGroqService:
    """Lazy proxy that initializes GroqService on first access"""
    def __getattr__(self, name):
        return getattr(get_groq_service(), name)


groq_service = _LazyGroqService()
