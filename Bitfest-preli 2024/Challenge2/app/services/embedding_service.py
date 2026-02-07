import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Optional
import os

from app.config import settings


class EmbeddingService:
    """Service for managing recipe embeddings using ChromaDB and Sentence Transformers"""
    
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not EmbeddingService._initialized:
            self._setup()
            EmbeddingService._initialized = True
    
    def _setup(self):
        """Initialize ChromaDB and embedding model"""
        # Create persist directory if it doesn't exist
        os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
        
        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIR,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        
        # Get or create collection for recipes
        self.collection = self.client.get_or_create_collection(
            name="recipes",
            metadata={"description": "Recipe embeddings for semantic search"}
        )
        
        # Initialize embedding model (runs locally, no API needed)
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def create_recipe_text(self, recipe: Dict) -> str:
        """Create a searchable text representation of a recipe"""
        parts = [f"Recipe: {recipe.get('name', 'Unknown')}"]
        
        if recipe.get('taste'):
            parts.append(f"Taste: {recipe['taste']}")
        
        if recipe.get('cuisine'):
            parts.append(f"Cuisine: {recipe['cuisine']}")
        
        if recipe.get('ingredients_required'):
            ingredients = recipe['ingredients_required']
            if isinstance(ingredients, list):
                if ingredients and isinstance(ingredients[0], dict):
                    ing_names = [ing.get('name', '') for ing in ingredients]
                else:
                    ing_names = ingredients
                parts.append(f"Ingredients: {', '.join(ing_names)}")
        
        if recipe.get('prep_time'):
            parts.append(f"Preparation time: {recipe['prep_time']} minutes")
        
        if recipe.get('instructions'):
            # Truncate instructions for embedding
            instructions = recipe['instructions'][:500]
            parts.append(f"Instructions: {instructions}")
        
        return " | ".join(parts)
    
    def add_recipe(self, recipe_id: int, recipe: Dict) -> None:
        """Add a recipe to the vector store"""
        text = self.create_recipe_text(recipe)
        embedding = self.model.encode(text).tolist()
        
        # Store in ChromaDB
        self.collection.upsert(
            ids=[str(recipe_id)],
            embeddings=[embedding],
            documents=[text],
            metadatas=[{
                "name": recipe.get("name", ""),
                "taste": recipe.get("taste", ""),
                "cuisine": recipe.get("cuisine", ""),
                "prep_time": str(recipe.get("prep_time", "")),
            }]
        )
    
    def search_recipes(
        self, 
        query: str, 
        n_results: int = 5,
        taste_filter: Optional[str] = None,
        cuisine_filter: Optional[str] = None
    ) -> List[Dict]:
        """Search for recipes similar to the query"""
        # Create query embedding
        query_embedding = self.model.encode(query).tolist()
        
        # Build where clause for filtering
        where_clause = None
        if taste_filter or cuisine_filter:
            conditions = []
            if taste_filter:
                conditions.append({"taste": {"$eq": taste_filter}})
            if cuisine_filter:
                conditions.append({"cuisine": {"$eq": cuisine_filter}})
            
            if len(conditions) == 1:
                where_clause = conditions[0]
            else:
                where_clause = {"$and": conditions}
        
        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_clause,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        recipes = []
        if results and results['ids'] and results['ids'][0]:
            for i, recipe_id in enumerate(results['ids'][0]):
                recipes.append({
                    "id": int(recipe_id),
                    "document": results['documents'][0][i] if results['documents'] else "",
                    "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                    "distance": results['distances'][0][i] if results['distances'] else 0
                })
        
        return recipes
    
    def delete_recipe(self, recipe_id: int) -> None:
        """Remove a recipe from the vector store"""
        self.collection.delete(ids=[str(recipe_id)])
    
    def get_recipe_count(self) -> int:
        """Get total number of recipes in the vector store"""
        return self.collection.count()


# Lazy singleton instance
_embedding_service = None


def get_embedding_service() -> EmbeddingService:
    """Get or create the singleton EmbeddingService instance"""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service


# For backward compatibility - lazy property via module-level attribute
class _LazyEmbeddingService:
    """Lazy proxy that initializes EmbeddingService on first access"""
    def __getattr__(self, name):
        return getattr(get_embedding_service(), name)


embedding_service = _LazyEmbeddingService()
