"""Configuration management."""
import os
from dotenv import load_dotenv
from typing import Optional


class Config:
    """Application configuration."""
    
    def __init__(self) -> None:
        """Load configuration from environment variables."""
        load_dotenv()
        self.ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
        self.model_name: str = os.getenv("MODEL_NAME", "qwen3.5:4b")
        self.timeout: int = int(os.getenv("TIMEOUT", "30"))
        self.max_steps: int = int(os.getenv("MAX_STEPS", "10"))
        self.max_tokens: int = int(os.getenv("MAX_TOKENS", "10000"))
        self.queue_size: int = int(os.getenv("QUEUE_SIZE", "2"))
        self.sessions_dir: str = os.getenv("SESSIONS_DIR", "./sessions")
        self.data_dir: str = os.getenv("DATA_DIR", "./data")
        
    def get_ollama_url(self) -> str:
        """Get Ollama server URL."""
        return self.ollama_url
    
    def get_model_name(self) -> str:
        """Get current model name."""
        return self.model_name
    
    def set_model_name(self, model: str) -> None:
        """Set model name.
        
        Args:
            model: Model name to set.
        """
        self.model_name = model
