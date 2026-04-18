"""LLM service layer."""
import json
from typing import Optional, Dict, Any
from src.clients.ollama_client import OllamaClient
from src.core.errors import LLMError
from src.core.logger import setup_logger


class LLMService:
    """Service for LLM interactions."""
    
    def __init__(self, client: OllamaClient) -> None:
        """Initialize LLM service.
        
        Args:
            client: Ollama client instance.
        """
        self.client = client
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
            LLMError: If generation fails.
        """
        try:
            return await self.client.generate_response(prompt, system_prompt)
        except Exception as e:
            self.logger.error(f"LLM generation failed: {e}", exc_info=True)
            raise
    
    def parse_action(self, response: str) -> Optional[Dict[str, Any]]:
        """Parse LLM response as action.
        
        Args:
            response: LLM response string.
            
        Returns:
            Parsed action dict or None if invalid.
        """
        try:
            data = json.loads(response)
            
            if "thought" in data and "action" in data and "args" in data:
                return data
            
            return None
            
        except json.JSONDecodeError:
            return None
    
    def parse_final_answer(self, response: str) -> Optional[str]:
        """Parse LLM response as final answer.
        
        Args:
            response: LLM response string.
            
        Returns:
            Final answer string or None if invalid.
        """
        try:
            data = json.loads(response)
            
            if "final_answer" in data:
                return data["final_answer"]
            
            return None
            
        except json.JSONDecodeError:
            return None
    
    def determine_response_type(self, response: str) -> str:
        """Determine response type.
        
        Args:
            response: LLM response string.
            
        Returns:
            "action" or "final_answer" or "invalid".
        """
        if self.parse_action(response):
            return "action"
        
        if self.parse_final_answer(response):
            return "final_answer"
        
        return "invalid"
