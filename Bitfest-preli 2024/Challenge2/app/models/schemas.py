from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


# ============== Ingredient Schemas ==============

class IngredientBase(BaseModel):
    name: str = Field(..., min_length=1, max_length=100, description="Name of the ingredient")
    quantity: float = Field(default=0, ge=0, description="Quantity of the ingredient")
    unit: str = Field(default="units", max_length=20, description="Unit of measurement")
    expiry_date: Optional[datetime] = Field(default=None, description="Expiry date of the ingredient")


class IngredientCreate(IngredientBase):
    """Schema for creating a new ingredient"""
    pass


class IngredientUpdate(BaseModel):
    """Schema for updating an ingredient"""
    name: Optional[str] = Field(default=None, min_length=1, max_length=100)
    quantity: Optional[float] = Field(default=None, ge=0)
    unit: Optional[str] = Field(default=None, max_length=20)
    expiry_date: Optional[datetime] = None


class IngredientResponse(IngredientBase):
    """Schema for ingredient response"""
    id: int
    created_at: datetime
    updated_at: datetime
    
    class Config:
        from_attributes = True


# ============== Recipe Schemas ==============

class RecipeIngredient(BaseModel):
    """Schema for ingredient in a recipe"""
    name: str
    quantity: Optional[str] = None  # e.g., "2 cups", "500g"


class RecipeBase(BaseModel):
    name: str = Field(..., min_length=1, max_length=200, description="Name of the recipe")
    ingredients_required: List[RecipeIngredient] = Field(default=[], description="List of required ingredients")
    taste: Optional[str] = Field(default=None, description="Taste profile: sweet, savory, spicy, etc.")
    cuisine: Optional[str] = Field(default=None, description="Cuisine type: Bengali, Italian, etc.")
    prep_time: Optional[int] = Field(default=None, ge=0, description="Preparation time in minutes")
    instructions: Optional[str] = Field(default=None, description="Cooking instructions")
    reviews: Optional[float] = Field(default=None, ge=0, le=5, description="Rating out of 5")


class RecipeCreate(RecipeBase):
    """Schema for creating a recipe from text"""
    pass


class RecipeImageCreate(BaseModel):
    """Schema for creating a recipe from image"""
    image_base64: str = Field(..., description="Base64 encoded image")
    filename: Optional[str] = Field(default="recipe_image.jpg", description="Original filename")


class RecipeResponse(BaseModel):
    """Schema for recipe response"""
    id: int
    name: str
    ingredients_required: list = Field(default=[])
    taste: Optional[str] = None
    cuisine: Optional[str] = None
    prep_time: Optional[int] = None
    instructions: Optional[str] = None
    reviews: Optional[float] = None
    source: Optional[str] = None
    source_type: str
    created_at: datetime
    
    class Config:
        from_attributes = True


# ============== Chat Schemas ==============

class ChatMessage(BaseModel):
    """Schema for chat message"""
    message: str = Field(..., min_length=1, description="User message to the chatbot")


class ChatResponse(BaseModel):
    """Schema for chat response"""
    response: str = Field(..., description="Chatbot response")
    suggested_recipes: List[str] = Field(default=[], description="List of suggested recipe names")
    available_ingredients_used: List[str] = Field(default=[], description="Ingredients from user's kitchen used")


# ============== File Parse Schema ==============

class FileParseRequest(BaseModel):
    """Schema for parsing recipe file"""
    file_path: Optional[str] = Field(default="my_fav_recipes.txt", description="Path to recipes file")


class FileParseResponse(BaseModel):
    """Schema for file parse response"""
    recipes_added: int
    recipe_names: List[str]
    message: str
