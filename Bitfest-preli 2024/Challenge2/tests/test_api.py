import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.models.database import Base, get_db

# Create in-memory SQLite database for testing
SQLALCHEMY_DATABASE_URL = "sqlite:///:memory:"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def override_get_db():
    try:
        db = TestingSessionLocal()
        yield db
    finally:
        db.close()


@pytest.fixture(scope="function")
def client():
    """Create a test client with fresh database for each test"""
    Base.metadata.create_all(bind=engine)
    app.dependency_overrides[get_db] = override_get_db
    
    with TestClient(app) as test_client:
        yield test_client
    
    Base.metadata.drop_all(bind=engine)


class TestIngredients:
    """Tests for Ingredients API"""
    
    def test_create_ingredient(self, client):
        """Test creating a new ingredient"""
        response = client.post(
            "/ingredients/",
            json={"name": "Chicken", "quantity": 2.0, "unit": "kg"}
        )
        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "Chicken"
        assert data["quantity"] == 2.0
        assert data["unit"] == "kg"
        assert "id" in data
    
    def test_get_all_ingredients(self, client):
        """Test retrieving all ingredients"""
        # First create an ingredient
        client.post("/ingredients/", json={"name": "Rice", "quantity": 5.0, "unit": "kg"})
        
        response = client.get("/ingredients/")
        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 1
    
    def test_update_ingredient(self, client):
        """Test updating an ingredient quantity"""
        # Create ingredient
        create_response = client.post(
            "/ingredients/",
            json={"name": "Onion", "quantity": 1.0, "unit": "kg"}
        )
        ingredient_id = create_response.json()["id"]
        
        # Update quantity
        response = client.put(
            f"/ingredients/{ingredient_id}",
            json={"quantity": 0.5}
        )
        assert response.status_code == 200
        assert response.json()["quantity"] == 0.5
    
    def test_delete_ingredient(self, client):
        """Test deleting an ingredient"""
        # Create ingredient
        create_response = client.post(
            "/ingredients/",
            json={"name": "Tomato", "quantity": 0.5, "unit": "kg"}
        )
        ingredient_id = create_response.json()["id"]
        
        # Delete
        response = client.delete(f"/ingredients/{ingredient_id}")
        assert response.status_code == 204
        
        # Verify deleted
        get_response = client.get(f"/ingredients/{ingredient_id}")
        assert get_response.status_code == 404


class TestRecipes:
    """Tests for Recipes API"""
    
    def test_create_recipe(self, client):
        """Test creating a new recipe"""
        response = client.post(
            "/recipes/text",
            json={
                "name": "Test Recipe",
                "ingredients_required": [
                    {"name": "Ingredient 1", "quantity": "100g"}
                ],
                "taste": "sweet",
                "cuisine": "Indian",
                "prep_time": 30,
                "instructions": "Test instructions"
            }
        )
        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "Test Recipe"
        assert data["taste"] == "sweet"
    
    def test_get_all_recipes(self, client):
        """Test retrieving all recipes"""
        response = client.get("/recipes/")
        assert response.status_code == 200
        assert isinstance(response.json(), list)


class TestChatbot:
    """Tests for Chatbot API"""
    
    def test_chat_endpoint(self, client):
        """Test chat endpoint (may return LLM not configured message)"""
        response = client.post(
            "/chat/",
            json={"message": "I want something sweet"}
        )
        assert response.status_code == 200
        data = response.json()
        assert "response" in data
        assert "suggested_recipes" in data
    
    def test_chatbot_status(self, client):
        """Test chatbot status endpoint"""
        response = client.get("/chat/status")
        assert response.status_code == 200
        data = response.json()
        assert "llm_available" in data
        assert "recipes_indexed" in data


class TestRootEndpoints:
    """Tests for root endpoints"""
    
    def test_root(self, client):
        """Test root endpoint"""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "Kitchen Buddy" in data["message"]
    
    def test_health(self, client):
        """Test health check endpoint"""
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"
