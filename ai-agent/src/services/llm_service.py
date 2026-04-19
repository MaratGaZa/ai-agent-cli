"""LLM service layer."""
import json
import re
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
    
    def _extract_json_from_markdown(self, response: str) -> str:
        """Extract JSON from markdown code blocks.
        
        Args:
            response: Response string that may contain markdown code blocks.
            
        Returns:
            Extracted JSON string or original if no code blocks found.
        """
        # Try to extract JSON from markdown code blocks
        pattern = r'```(?:json)?\s*(\{.*?\})\s*```'
        match = re.search(pattern, response, re.DOTALL)
        
        if match:
            return match.group(1)
        
        return response
    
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
            # Extract JSON from markdown if present
            cleaned_response = self._extract_json_from_markdown(response)
            data = json.loads(cleaned_response)
            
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
            # Extract JSON from markdown if present
            cleaned_response = self._extract_json_from_markdown(response)
            
            # Try to parse as single JSON object
            try:
                data = json.loads(cleaned_response)
                if "final_answer" in data:
                    return self._unescape_string(data["final_answer"])
            except json.JSONDecodeError:
                pass
            
            # If that fails, try to extract final_answer from multiple JSON objects
            # Handle multiline strings with newlines
            pattern = r'"final_answer"\s*:\s*"((?:[^"\\]|\\.)*)"'
            match = re.search(pattern, cleaned_response, re.DOTALL)
            if match:
                return self._unescape_string(match.group(1))
            
            return None
            
        except Exception:
            return None
    
    def _unescape_string(self, s: str) -> str:
        """Unescape escaped characters in string.
        
        Args:
            s: String with escaped characters.
            
        Returns:
            Unescaped string.
        """
        # Common escape sequences
        s = s.replace('\\n', '\n')
        s = s.replace('\\t', '\t')
        s = s.replace('\\r', '\r')
        s = s.replace('\\"', '"')
        s = s.replace("\\'", "'")
        s = s.replace('\\\\', '\\')
        return s
    
    def determine_response_type(self, response: str) -> str:
        """Determine response type.
        
        Args:
            response: LLM response string.
            
        Returns:
            "action" or "final_answer" or "invalid".
        """
        # Check for final_answer first (prioritize direct answers)
        if self.parse_final_answer(response):
            return "final_answer"
        
        # Then check for action
        if self.parse_action(response):
            return "action"
        
        return "invalid"
