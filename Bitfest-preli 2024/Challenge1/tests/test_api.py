"""
Tests for Banglish to Bengali Transliteration API
"""

import pytest
from fastapi.testclient import TestClient
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# Mock model for testing (since actual model may not be available)
class MockTensorDict:
    """Dict-like object that supports .to(device) like real tokenizer output"""
    def __init__(self, data):
        self._data = data
    
    def to(self, device):
        return self
    
    def keys(self):
        return self._data.keys()
    
    def __getitem__(self, key):
        return self._data[key]
    
    def items(self):
        return self._data.items()


class MockTokenizer:
    pad_token_id = 0
    
    def __call__(self, text, **kwargs):
        import torch
        return MockTensorDict({
            "input_ids": torch.tensor([[1, 2, 3, 4, 5]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 1]])
        })
    
    def decode(self, ids, **kwargs):
        return "মক আউটপুট"  # Mock output
    
    @classmethod
    def from_pretrained(cls, path):
        return cls()


class MockModel:
    def __init__(self):
        self._device = "cpu"
    
    @property
    def device(self):
        return self._device
    
    def to(self, device):
        self._device = device
        return self
    
    def eval(self):
        return self
    
    def num_parameters(self):
        return 300000000
    
    def generate(self, **kwargs):
        import torch
        return torch.tensor([[1, 2, 3, 4, 5]])
    
    @classmethod
    def from_pretrained(cls, path):
        return cls()


@pytest.fixture
def client():
    """Create test client with mocked model"""
    from app import main
    
    # Mock the model loading
    main.model = MockModel()
    main.tokenizer = MockTokenizer()
    main.device = "cpu"
    
    with TestClient(main.app) as client:
        yield client


class TestRootEndpoints:
    """Test basic endpoints"""
    
    def test_root(self, client):
        """Test root endpoint"""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "Transliterator" in data["message"]
    
    def test_health(self, client):
        """Test health check"""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] == True
    
    def test_examples(self, client):
        """Test examples endpoint"""
        response = client.get("/examples")
        assert response.status_code == 200
        data = response.json()
        assert "examples" in data
        assert len(data["examples"]) > 0


class TestTransliteration:
    """Test transliteration endpoints"""
    
    def test_single_transliteration(self, client):
        """Test single text transliteration"""
        response = client.post(
            "/transliterate",
            json={"text": "ami tomake bhalobashi"}
        )
        assert response.status_code == 200
        data = response.json()
        assert "input" in data
        assert "output" in data
        assert data["input"] == "ami tomake bhalobashi"
    
    def test_single_with_custom_beams(self, client):
        """Test transliteration with custom beam count"""
        response = client.post(
            "/transliterate",
            json={"text": "tumi kemon acho", "num_beams": 3}
        )
        assert response.status_code == 200
    
    def test_batch_transliteration(self, client):
        """Test batch transliteration"""
        response = client.post(
            "/transliterate/batch",
            json={
                "texts": [
                    "ami tomake bhalobashi",
                    "tumi kemon acho",
                    "bangladesh amar desh"
                ]
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "results" in data
        assert "count" in data
        assert data["count"] == 3
        assert len(data["results"]) == 3
    
    def test_empty_text_validation(self, client):
        """Test validation for empty text"""
        response = client.post(
            "/transliterate",
            json={"text": ""}
        )
        assert response.status_code == 422  # Validation error
    
    def test_long_text_truncation(self, client):
        """Test handling of long text"""
        long_text = "ami " * 200  # Very long text
        response = client.post(
            "/transliterate",
            json={"text": long_text[:500]}  # Within limit
        )
        assert response.status_code == 200


class TestValidation:
    """Test input validation"""
    
    def test_invalid_num_beams(self, client):
        """Test invalid beam count"""
        response = client.post(
            "/transliterate",
            json={"text": "test", "num_beams": 100}  # Too high
        )
        assert response.status_code == 422
    
    def test_empty_batch(self, client):
        """Test empty batch"""
        response = client.post(
            "/transliterate/batch",
            json={"texts": []}
        )
        assert response.status_code == 422
    
    def test_missing_required_field(self, client):
        """Test missing required field"""
        response = client.post(
            "/transliterate",
            json={}
        )
        assert response.status_code == 422


# Integration tests (require actual model)
class TestIntegration:
    """Integration tests - skip if model not available"""
    
    @pytest.mark.skip(reason="Requires trained model")
    def test_real_transliteration(self, client):
        """Test with real model"""
        response = client.post(
            "/transliterate",
            json={"text": "ami tomake bhalobashi"}
        )
        data = response.json()
        # Check if output contains Bengali script
        assert any('\u0980' <= c <= '\u09FF' for c in data["output"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
