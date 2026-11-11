"""Wrapper around the Groq OpenAI-compatible Chat Completions API.

This is a PLACEHOLDER integration: set GROQ_API_KEY in your .env to activate
it. Model defaults to the value of GROQ_MODEL (qwen/qwen3.8-27b) — change it
in .env if Groq renames or swaps the model.
"""
from typing import Optional

import requests

from app import config


class GroqClient:
    def __init__(self, api_key: str = config.GROQ_API_KEY, model: str = config.GROQ_MODEL,
                 base_url: str = config.GROQ_BASE_URL) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def generate(self, prompt: str) -> str:
        """Returns the model's answer, or an ERROR: ... string on failure."""
        if not self.is_configured():
            return ("ERROR: GROQ_API_KEY is not set. Add it to your .env file "
                    "(see .env.example) and restart the server.")
        try:
            r = requests.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                },
                timeout=60,
            )
            if r.status_code != 200:
                return f"ERROR: Groq API returned {r.status_code}: {r.text[:300]}"
            data = r.json()
            return data["choices"][0]["message"]["content"]
        except requests.RequestException as e:
            return f"ERROR: could not reach Groq API ({e})"
        except (KeyError, IndexError):
            return "ERROR: unexpected response shape from Groq API"
