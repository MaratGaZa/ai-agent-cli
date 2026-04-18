"""Session management for chat memory."""
import yaml
from typing import Optional, Callable
from src.core.logger import setup_logger


class Session:
    """Represents a chat session with memory."""
    
    def __init__(
        self,
        session_id: str,
        token_limit: int = 10000
    ) -> None:
        """Initialize session.
        
        Args:
            session_id: Unique session identifier.
            token_limit: Maximum tokens in memory.
        """
        self.session_id = session_id
        self.messages: list[dict] = []
        self.token_count = 0
        self.token_limit = token_limit
        self.logger = setup_logger()
    
    def add_message(self, role: str, content: str) -> None:
        """Add message to session.
        
        Args:
            role: Message role (user/assistant).
            content: Message content.
        """
        self.messages.append({
            "role": role,
            "content": content
        })
        
        self._update_token_count()
    
    def _update_token_count(self) -> None:
        """Update token count (approximate)."""
        total_chars = sum(len(msg["content"]) for msg in self.messages)
        self.token_count = total_chars // 4
    
    def is_token_limit_exceeded(self) -> bool:
        """Check if token limit is exceeded.
        
        Returns:
            True if exceeded, False otherwise.
        """
        return self.token_count >= self.token_limit
    
    def to_yaml(self) -> str:
        """Serialize session to YAML.
        
        Returns:
            YAML string.
        """
        data = {
            "session_id": self.session_id,
            "messages": self.messages,
            "token_count": self.token_count
        }
        
        return yaml.dump(data, default_flow_style=False)
    
    @classmethod
    def from_yaml(cls, yaml_str: str) -> "Session":
        """Deserialize session from YAML.
        
        Args:
            yaml_str: YAML string.
            
        Returns:
            Session instance.
        """
        data = yaml.safe_load(yaml_str)
        
        session = cls(
            session_id=data.get("session_id", "unknown"),
            token_limit=data.get("token_limit", 10000)
        )
        
        session.messages = data.get("messages", [])
        session.token_count = data.get("token_count", 0)
        
        return session
    
    async def compress_memory(
        self,
        llm_service: Callable
    ) -> str:
        """Compress memory using LLM.
        
        Args:
            llm_service: LLM service for summarization (async callable).
            
        Returns:
            Compressed summary.
        """
        messages_text = "\n".join(
            f"{msg['role']}: {msg['content']}"
            for msg in self.messages
        )
        
        prompt = f"Summarize the following conversation:\n{messages_text}"
        
        try:
            summary = await llm_service(prompt)
            self.messages = [
                {"role": "system", "content": f"Conversation summary: {summary}"}
            ]
            self._update_token_count()
            
            return summary
            
        except Exception as e:
            self.logger.error(f"Memory compression failed: {e}", exc_info=True)
            return "Compression failed"
    
    def clear(self) -> None:
        """Clear session memory."""
        self.messages = []
        self.token_count = 0
