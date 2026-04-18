"""Ollama HTTP client."""
import httpx
from typing import Optional
from src.core.errors import LLMUnavailableError, LLMTimeoutError
from src.core.logger import setup_logger


class OllamaClient:
    """Client for Ollama LLM API."""
    
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: int = 30
    ) -> None:
        """Initialize Ollama client.
        
        Args:
            base_url: Ollama server URL.
            model: Model name.
            timeout: Request timeout in seconds.
        """
        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        self.logger = setup_logger()
    
    async def generate_response(
        self,
        prompt: str,
        system_prompt: Optional[str] = None
    ) -> str:
        """Generate response from LLM.
        
        Args:
            prompt: User prompt.
            system_prompt: Optional system prompt.
            
        Returns:
            LLM response content.
            
        Raises:
            LLMUnavailableError: If LLM is unavailable.
            LLMTimeoutError: If request times out.
        """
        url = f"{self.base_url}/api/generate"
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False
        }
        
        if system_prompt:
            payload["system"] = system_prompt
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                
                content = data.get("message", {}).get("content", "")
                return content
                
        except httpx.ConnectError as e:
            self.logger.error("LLM connection failed", exc_info=True)
            raise LLMUnavailableError("LLM is unavailable") from e
            
        except httpx.TimeoutException as e:
            self.logger.error("LLM request timeout", exc_info=True)
            raise LLMTimeoutError("Request timeout") from e
            
        except httpx.HTTPError as e:
            self.logger.error("LLM HTTP error", exc_info=True)
            raise LLMUnavailableError("LLM is unavailable") from e
