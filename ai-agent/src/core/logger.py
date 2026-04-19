"""Structured logging configuration."""
import logging
import sys
from typing import Any


def setup_logger(name: str = "ai-agent") -> logging.Logger:
    """Setup structured logger.
    
    Args:
        name: Logger name.
        
    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # Only add handler if not already added
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.INFO)
        
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        handler.setFormatter(formatter)
        
        logger.addHandler(handler)
    
    return logger


def log_error(logger: logging.Logger, message: str, **kwargs: Any) -> None:
    """Log error with structured data.
    
    Args:
        logger: Logger instance.
        message: Error message.
        **kwargs: Additional context.
    """
    logger.error(message, extra=kwargs, exc_info=True)


def log_info(logger: logging.Logger, message: str, **kwargs: Any) -> None:
    """Log info with structured data.
    
    Args:
        logger: Logger instance.
        message: Info message.
        **kwargs: Additional context.
    """
    logger.info(message, extra=kwargs)
