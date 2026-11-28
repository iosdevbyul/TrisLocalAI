"""Shared local AI coordination."""
from .configuration import Configuration
from .engine import AIEngine, InferenceRequest, InferenceResponse, Message
from .ollama_client import OllamaClient

__all__ = [
    "AIEngine", "Configuration", "InferenceRequest", "InferenceResponse",
    "Message", "OllamaClient",
]
