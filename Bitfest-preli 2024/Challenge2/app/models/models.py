from sqlalchemy import Column, Integer, String, Float, Text, DateTime, JSON
from sqlalchemy.sql import func
from app.models.database import Base


class Ingredient(Base):
    """Model for storing available ingredients in Mofa's kitchen"""
    __tablename__ = "ingredients"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False, index=True)
    quantity = Column(Float, default=0)
    unit = Column(String(20), default="units")  # e.g., kg, g, liters, pieces
    expiry_date = Column(DateTime, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    
    def __repr__(self):
        return f"<Ingredient {self.name}: {self.quantity} {self.unit}>"


class Recipe(Base):
    """Model for storing favorite recipes"""
    __tablename__ = "recipes"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), nullable=False, index=True)
    ingredients_required = Column(JSON, default=list)  # List of ingredient names with quantities
    taste = Column(String(50), nullable=True)  # sweet, savory, spicy, sour, umami
    cuisine = Column(String(50), nullable=True)  # Bengali, Italian, Chinese, etc.
    prep_time = Column(Integer, nullable=True)  # in minutes
    instructions = Column(Text, nullable=True)
    reviews = Column(Float, nullable=True)  # rating out of 5
    source = Column(String(255), nullable=True)  # file path, URL, or 'manual'
    source_type = Column(String(20), default="text")  # text, image, manual
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    def __repr__(self):
        return f"<Recipe {self.name}>"
