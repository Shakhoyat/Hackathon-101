from fastapi import APIRouter, Depends, HTTPException, status, UploadFile, File
from sqlalchemy.orm import Session
from typing import List, Optional
import json
import re

from app.models.database import get_db
from app.models.models import Recipe
from app.models.schemas import (
    RecipeCreate,
    RecipeResponse,
    FileParseRequest,
    FileParseResponse
)
from app.services.embedding_service import embedding_service

router = APIRouter()


def parse_recipe_from_text(text: str) -> dict:
    """Parse recipe details from raw text"""
    recipe_data = {
        "name": "Unknown Recipe",
        "ingredients_required": [],
        "taste": None,
        "cuisine": None,
        "prep_time": None,
        "instructions": text,
        "reviews": None
    }
    
    lines = text.strip().split('\n')
    current_section = None
    instructions_lines = []
    ingredients_lines = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        lower_line = line.lower()
        
        # Detect recipe name (usually first non-empty line or after "Recipe:")
        if lower_line.startswith("recipe:") or lower_line.startswith("name:"):
            recipe_data["name"] = line.split(":", 1)[1].strip()
        elif recipe_data["name"] == "Unknown Recipe" and current_section is None:
            # First line might be the name
            if len(line) < 100 and not any(kw in lower_line for kw in ["ingredient", "instruction", "step"]):
                recipe_data["name"] = line
        
        # Detect sections
        if "ingredient" in lower_line and ":" in line:
            current_section = "ingredients"
            continue
        elif any(kw in lower_line for kw in ["instruction", "direction", "step", "method", "preparation"]) and ":" in line:
            current_section = "instructions"
            continue
        elif "taste:" in lower_line:
            recipe_data["taste"] = line.split(":", 1)[1].strip().lower()
            continue
        elif "cuisine:" in lower_line:
            recipe_data["cuisine"] = line.split(":", 1)[1].strip()
            continue
        elif "prep time:" in lower_line or "preparation time:" in lower_line or "time:" in lower_line:
            time_str = line.split(":", 1)[1].strip()
            # Extract number
            numbers = re.findall(r'\d+', time_str)
            if numbers:
                recipe_data["prep_time"] = int(numbers[0])
            continue
        elif "rating:" in lower_line or "review:" in lower_line:
            rating_str = line.split(":", 1)[1].strip()
            numbers = re.findall(r'[\d.]+', rating_str)
            if numbers:
                recipe_data["reviews"] = min(float(numbers[0]), 5.0)
            continue
        
        # Add to appropriate section
        if current_section == "ingredients":
            # Clean up ingredient line (remove bullets, numbers)
            clean_line = re.sub(r'^[\d\-\*\•\.]+\s*', '', line)
            if clean_line:
                ingredients_lines.append({"name": clean_line, "quantity": None})
        elif current_section == "instructions":
            instructions_lines.append(line)
    
    if ingredients_lines:
        recipe_data["ingredients_required"] = ingredients_lines
    if instructions_lines:
        recipe_data["instructions"] = "\n".join(instructions_lines)
    
    return recipe_data


def parse_recipes_file(file_content: str) -> List[dict]:
    """Parse multiple recipes from a file"""
    recipes = []
    
    # Try to split by common delimiters
    # First try "---" separator
    if "---" in file_content:
        sections = file_content.split("---")
    # Try double newline separation
    elif "\n\n\n" in file_content:
        sections = file_content.split("\n\n\n")
    # Try "Recipe:" as separator
    elif file_content.lower().count("recipe:") > 1:
        sections = re.split(r'(?=Recipe:)', file_content, flags=re.IGNORECASE)
    else:
        # Treat entire file as one recipe
        sections = [file_content]
    
    for section in sections:
        section = section.strip()
        if section and len(section) > 10:  # Skip very short sections
            recipe = parse_recipe_from_text(section)
            if recipe["name"] != "Unknown Recipe" or recipe["ingredients_required"]:
                recipes.append(recipe)
    
    return recipes


@router.post("/text", response_model=RecipeResponse, status_code=status.HTTP_201_CREATED)
def add_recipe_from_text(recipe: RecipeCreate, db: Session = Depends(get_db)):
    """
    Add a new recipe from text input.
    
    - **name**: Recipe name (required)
    - **ingredients_required**: List of ingredients with quantities
    - **taste**: Taste profile (sweet, savory, spicy, etc.)
    - **cuisine**: Cuisine type (Bengali, Italian, etc.)
    - **prep_time**: Preparation time in minutes
    - **instructions**: Cooking instructions
    - **reviews**: Rating out of 5
    """
    # Convert ingredients to JSON-serializable format
    ingredients_data = [ing.model_dump() for ing in recipe.ingredients_required]
    
    db_recipe = Recipe(
        name=recipe.name,
        ingredients_required=ingredients_data,
        taste=recipe.taste,
        cuisine=recipe.cuisine,
        prep_time=recipe.prep_time,
        instructions=recipe.instructions,
        reviews=recipe.reviews,
        source="manual",
        source_type="text"
    )
    
    db.add(db_recipe)
    db.commit()
    db.refresh(db_recipe)
    
    # Add to vector store for semantic search
    embedding_service.add_recipe(db_recipe.id, {
        "name": db_recipe.name,
        "ingredients_required": db_recipe.ingredients_required,
        "taste": db_recipe.taste,
        "cuisine": db_recipe.cuisine,
        "prep_time": db_recipe.prep_time,
        "instructions": db_recipe.instructions
    })
    
    return db_recipe


@router.get("/", response_model=List[RecipeResponse])
def get_all_recipes(
    skip: int = 0,
    limit: int = 100,
    taste: Optional[str] = None,
    cuisine: Optional[str] = None,
    search: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """
    Get all recipes with optional filtering.
    
    - **skip**: Pagination offset
    - **limit**: Maximum records to return
    - **taste**: Filter by taste (sweet, savory, spicy, etc.)
    - **cuisine**: Filter by cuisine type
    - **search**: Search in recipe name
    """
    query = db.query(Recipe)
    
    if taste:
        query = query.filter(Recipe.taste.ilike(f"%{taste}%"))
    if cuisine:
        query = query.filter(Recipe.cuisine.ilike(f"%{cuisine}%"))
    if search:
        query = query.filter(Recipe.name.ilike(f"%{search}%"))
    
    recipes = query.offset(skip).limit(limit).all()
    return recipes


@router.get("/{recipe_id}", response_model=RecipeResponse)
def get_recipe(recipe_id: int, db: Session = Depends(get_db)):
    """Get a specific recipe by ID"""
    recipe = db.query(Recipe).filter(Recipe.id == recipe_id).first()
    if not recipe:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Recipe with id {recipe_id} not found"
        )
    return recipe


@router.delete("/{recipe_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_recipe(recipe_id: int, db: Session = Depends(get_db)):
    """Delete a recipe"""
    recipe = db.query(Recipe).filter(Recipe.id == recipe_id).first()
    if not recipe:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Recipe with id {recipe_id} not found"
        )
    
    # Remove from vector store
    embedding_service.delete_recipe(recipe_id)
    
    db.delete(recipe)
    db.commit()
    return None


@router.post("/parse-file", response_model=FileParseResponse)
def parse_recipes_from_file(
    request: FileParseRequest,
    db: Session = Depends(get_db)
):
    """
    Parse recipes from my_fav_recipes.txt file and store them.
    
    - **file_path**: Path to the recipes file (default: my_fav_recipes.txt)
    """
    import os
    
    file_path = request.file_path or "my_fav_recipes.txt"
    
    if not os.path.exists(file_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"File not found: {file_path}"
        )
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Error reading file: {str(e)}"
        )
    
    recipes = parse_recipes_file(content)
    
    if not recipes:
        return FileParseResponse(
            recipes_added=0,
            recipe_names=[],
            message="No recipes could be parsed from the file"
        )
    
    added_names = []
    for recipe_data in recipes:
        # Check if recipe already exists
        existing = db.query(Recipe).filter(Recipe.name.ilike(recipe_data["name"])).first()
        if existing:
            continue
        
        db_recipe = Recipe(
            name=recipe_data["name"],
            ingredients_required=recipe_data["ingredients_required"],
            taste=recipe_data["taste"],
            cuisine=recipe_data["cuisine"],
            prep_time=recipe_data["prep_time"],
            instructions=recipe_data["instructions"],
            reviews=recipe_data["reviews"],
            source=file_path,
            source_type="text"
        )
        
        db.add(db_recipe)
        db.commit()
        db.refresh(db_recipe)
        
        # Add to vector store
        embedding_service.add_recipe(db_recipe.id, recipe_data)
        added_names.append(db_recipe.name)
    
    return FileParseResponse(
        recipes_added=len(added_names),
        recipe_names=added_names,
        message=f"Successfully parsed and added {len(added_names)} recipes"
    )


@router.get("/search/semantic", response_model=List[dict])
def semantic_search_recipes(
    query: str,
    limit: int = 5,
    taste: Optional[str] = None,
    cuisine: Optional[str] = None
):
    """
    Semantic search for recipes using natural language.
    
    - **query**: Natural language query (e.g., "something sweet with chocolate")
    - **limit**: Maximum results to return
    - **taste**: Optional taste filter
    - **cuisine**: Optional cuisine filter
    """
    results = embedding_service.search_recipes(
        query=query,
        n_results=limit,
        taste_filter=taste,
        cuisine_filter=cuisine
    )
    
    return results
