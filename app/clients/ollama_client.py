"""Thin wrapper around the local Ollama REST API, used only for embeddings.

Install:  https://ollama.com
Model:    ollama pull nomic-embed-text
"""
from typing import List, Optional

import requests

from app import config


class OllamaClient:
    def __init__(self, host: str = config.OLLAMA_HOST, port: int = config.OLLAMA_PORT,
                 embed_model: str = config.OLLAMA_EMBED_MODEL) -> None:
        self.base_url = f"http://{host}:{port}"
        self.embed_model = embed_model

    def is_available(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=2)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def embed(self, text: str) -> Optional[List[float]]:
        """Returns None if Ollama is unreachable or the model is missing."""
        try:
            r = requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.embed_model, "prompt": text},
                timeout=30,
            )
            if r.status_code != 200:
                return None
            return r.json().get("embedding")
        except requests.RequestException:
            return None
