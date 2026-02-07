from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import List

from app.models.database import get_db
from app.models.models import Ingredient
from app.models.schemas import (
    IngredientCreate, 
    IngredientUpdate, 
    IngredientResponse
)

router = APIRouter()


@router.post("/", response_model=IngredientResponse, status_code=status.HTTP_201_CREATED)
def create_ingredient(ingredient: IngredientCreate, db: Session = Depends(get_db)):
    """
    Add a new ingredient to the kitchen inventory.
    
    - **name**: Name of the ingredient (required)
    - **quantity**: Amount available (default: 0)
    - **unit**: Unit of measurement (default: "units")
    - **expiry_date**: Optional expiry date
    """
    # Check if ingredient already exists
    existing = db.query(Ingredient).filter(Ingredient.name.ilike(ingredient.name)).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Ingredient '{ingredient.name}' already exists. Use PUT to update."
        )
    
    db_ingredient = Ingredient(**ingredient.model_dump())
    db.add(db_ingredient)
    db.commit()
    db.refresh(db_ingredient)
    return db_ingredient


@router.get("/", response_model=List[IngredientResponse])
def get_all_ingredients(
    skip: int = 0, 
    limit: int = 100, 
    search: str = None,
    db: Session = Depends(get_db)
):
    """
    Get all available ingredients in the kitchen.
    
    - **skip**: Number of records to skip (pagination)
    - **limit**: Maximum number of records to return
    - **search**: Optional search term to filter by name
    """
    query = db.query(Ingredient)
    
    if search:
        query = query.filter(Ingredient.name.ilike(f"%{search}%"))
    
    ingredients = query.offset(skip).limit(limit).all()
    return ingredients


@router.get("/{ingredient_id}", response_model=IngredientResponse)
def get_ingredient(ingredient_id: int, db: Session = Depends(get_db)):
    """
    Get a specific ingredient by ID.
    """
    ingredient = db.query(Ingredient).filter(Ingredient.id == ingredient_id).first()
    if not ingredient:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ingredient with id {ingredient_id} not found"
        )
    return ingredient


@router.put("/{ingredient_id}", response_model=IngredientResponse)
def update_ingredient(
    ingredient_id: int, 
    ingredient_update: IngredientUpdate, 
    db: Session = Depends(get_db)
):
    """
    Update an ingredient (e.g., after shopping or cooking).
    
    - Use this to update quantity after shopping
    - Use this to reduce quantity after cooking
    """
    db_ingredient = db.query(Ingredient).filter(Ingredient.id == ingredient_id).first()
    if not db_ingredient:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ingredient with id {ingredient_id} not found"
        )
    
    update_data = ingredient_update.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(db_ingredient, field, value)
    
    db.commit()
    db.refresh(db_ingredient)
    return db_ingredient


@router.delete("/{ingredient_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_ingredient(ingredient_id: int, db: Session = Depends(get_db)):
    """
    Remove an ingredient from the inventory.
    """
    db_ingredient = db.query(Ingredient).filter(Ingredient.id == ingredient_id).first()
    if not db_ingredient:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ingredient with id {ingredient_id} not found"
        )
    
    db.delete(db_ingredient)
    db.commit()
    return None


@router.post("/bulk", response_model=List[IngredientResponse], status_code=status.HTTP_201_CREATED)
def bulk_add_ingredients(ingredients: List[IngredientCreate], db: Session = Depends(get_db)):
    """
    Add multiple ingredients at once (useful after shopping).
    """
    created_ingredients = []
    for ingredient in ingredients:
        # Check if exists, update if so
        existing = db.query(Ingredient).filter(Ingredient.name.ilike(ingredient.name)).first()
        if existing:
            # Update quantity (add to existing)
            existing.quantity += ingredient.quantity
            db.commit()
            db.refresh(existing)
            created_ingredients.append(existing)
        else:
            db_ingredient = Ingredient(**ingredient.model_dump())
            db.add(db_ingredient)
            db.commit()
            db.refresh(db_ingredient)
            created_ingredients.append(db_ingredient)
    
    return created_ingredients
