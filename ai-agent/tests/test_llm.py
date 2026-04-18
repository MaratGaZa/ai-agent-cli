"""Unit tests for LLM client."""
import pytest
from unittest.mock import AsyncMock, Mock, patch
import httpx
from src.clients.ollama_client import OllamaClient
from src.core.errors import LLMTimeoutError, LLMUnavailableError


class TestOllamaClient:
    """Test Ollama client functionality."""

    @pytest.fixture
    def client(self):
        """Create Ollama client instance."""
        return OllamaClient(base_url="http://localhost:11434", model="qwen3.5:4b")

    @pytest.mark.asyncio
    async def test_generate_response_success(self, client):
        """Test successful response generation."""
        response = {
            "message": {
                "content": '{"thought": "test", "action": "weather", "args": {"city": "Moscow"}}'
            }
        }
        
        mock_response = Mock()
        mock_response.json.return_value = response
        mock_response.status_code = 200
        
        with patch('httpx.AsyncClient') as mock_client_class:
            mock_instance = AsyncMock()
            mock_instance.post.return_value = mock_response
            mock_instance.__aenter__.return_value = mock_instance
            mock_instance.__aexit__.return_value = None
            mock_client_class.return_value = mock_instance
            
            result = await client.generate_response("test prompt")
            
            assert result == response["message"]["content"]
            mock_instance.post.assert_called_once()

    @pytest.mark.asyncio
    async def test_generate_response_llm_unavailable(self, client):
        """Test LLM unavailable error."""
        with patch('httpx.AsyncClient') as mock_client_class:
            mock_instance = AsyncMock()
            mock_instance.__aenter__.side_effect = httpx.ConnectError("Connection failed")
            mock_client_class.return_value = mock_instance
            
            with pytest.raises(LLMUnavailableError):
                await client.generate_response("test prompt")

    @pytest.mark.asyncio
    async def test_generate_response_timeout(self, client):
        """Test request timeout."""
        with patch('httpx.AsyncClient') as mock_client_class:
            mock_instance = AsyncMock()
            mock_instance.__aenter__.side_effect = httpx.TimeoutException("Timeout")
            mock_client_class.return_value = mock_instance
            
            with pytest.raises(LLMTimeoutError):
                await client.generate_response("test prompt")

    @pytest.mark.asyncio
    async def test_generate_response_empty_response(self, client):
        """Test empty response from LLM."""
        response = {"message": {"content": ""}}
        
        mock_response = Mock()
        mock_response.json.return_value = response
        mock_response.status_code = 200
        
        with patch('httpx.AsyncClient') as mock_client_class:
            mock_instance = AsyncMock()
            mock_instance.post.return_value = mock_response
            mock_instance.__aenter__.return_value = mock_instance
            mock_instance.__aexit__.return_value = None
            mock_client_class.return_value = mock_instance
            
            result = await client.generate_response("test prompt")
            assert result == ""

    @pytest.mark.asyncio
    async def test_generate_response_invalid_json(self, client):
        """Test invalid JSON response from LLM."""
        response = {"message": {"content": "not a json"}}
        
        mock_response = Mock()
        mock_response.json.return_value = response
        mock_response.status_code = 200
        
        with patch('httpx.AsyncClient') as mock_client_class:
            mock_instance = AsyncMock()
            mock_instance.post.return_value = mock_response
            mock_instance.__aenter__.return_value = mock_instance
            mock_instance.__aexit__.return_value = None
            mock_client_class.return_value = mock_instance
            
            result = await client.generate_response("test prompt")
            assert result == "not a json"

    @pytest.mark.asyncio
    async def test_generate_response_with_system_prompt(self, client):
        """Test response generation with system prompt."""
        response = {
            "message": {
                "content": '{"final_answer": "test answer"}'
            }
        }
        
        mock_response = Mock()
        mock_response.json.return_value = response
        mock_response.status_code = 200
        
        with patch('httpx.AsyncClient') as mock_client_class:
            mock_instance = AsyncMock()
            mock_instance.post.return_value = mock_response
            mock_instance.__aenter__.return_value = mock_instance
            mock_instance.__aexit__.return_value = None
            mock_client_class.return_value = mock_instance
            
            result = await client.generate_response("test prompt", system_prompt="You are an assistant")
            
            assert result == response["message"]["content"]

    @pytest.mark.asyncio
    async def test_generate_response_http_error(self, client):
        """Test HTTP error response."""
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError("Server error", request=Mock(), response=mock_response)
        
        with patch('httpx.AsyncClient') as mock_client_class:
            mock_instance = AsyncMock()
            mock_instance.post.return_value = mock_response
            mock_instance.__aenter__.return_value = mock_instance
            mock_instance.__aexit__.return_value = None
            mock_client_class.return_value = mock_instance
            
            with pytest.raises(LLMUnavailableError):
                await client.generate_response("test prompt")

    def test_client_initialization(self):
        """Test client initialization with parameters."""
        client = OllamaClient(base_url="http://localhost:11434", model="qwen3.5:4b")
        assert client.base_url == "http://localhost:11434"
        assert client.model == "qwen3.5:4b"
        assert client.timeout == 30

    def test_client_initialization_custom_timeout(self):
        """Test client initialization with custom timeout."""
        client = OllamaClient(base_url="http://localhost:11434", model="qwen3.5:4b", timeout=60)
        assert client.timeout == 60
