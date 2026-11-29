"""Canonical SHA-256 model identities and verification errors."""
import re
from dataclasses import dataclass

from .exceptions import LocalAIError


class ModelIdentityRejected(LocalAIError):
    """Model identity could not be verified before chat dispatch."""


class ModelIdentityUnverified(LocalAIError):
    """Chat was dispatched but its model identity could not be verified."""


def normalize_digest(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("Model digest must be a string")
    digest = value.removeprefix("sha256:").lower()
    if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("Expected a complete SHA-256 model digest")
    return digest


@dataclass(frozen=True, slots=True)
class ModelIdentity:
    digest: str
    ollama_version: str
