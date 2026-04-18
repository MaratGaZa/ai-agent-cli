"""Custom error classes for the AI agent."""


class LLMError(Exception):
    """Base exception for LLM-related errors."""
    pass


class LLMUnavailableError(LLMError):
    """Raised when LLM is unavailable."""
    pass


class LLMTimeoutError(LLMError):
    """Raised when LLM request times out."""
    pass


class ToolExecutionError(Exception):
    """Raised when tool execution fails."""
    pass


class MemoryError(Exception):
    """Raised when memory operations fail."""
    pass


class ValidationError(Exception):
    """Raised when validation fails."""
    pass
