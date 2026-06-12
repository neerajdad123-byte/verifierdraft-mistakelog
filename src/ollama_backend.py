"""
Ollama backend — runs draft + target models via Ollama REST API.

Both models are already downloaded and ready:
  - tinyllama:latest (1B, Q4_0, 0.6GB)  — draft
  - qwen2.5:7b (7.6B, Q4_K_M, 4.7GB)    — target
Total: ~5.3GB — fits in 6GB VRAM with room for overhead.
"""

import json
import logging
import time
import requests
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)


class OllamaBackend:
    """Manages both draft and target models via Ollama."""

    def __init__(
        self,
        draft_model: str = "tinyllama:latest",
        target_model: str = "qwen2.5:7b",
        base_url: str = "http://localhost:11434",
    ):
        self.draft_model = draft_model
        self.target_model = target_model
        self.base_url = base_url

        # Check models are available
        r = requests.get(f"{base_url}/api/tags", timeout=10)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]

        if draft_model not in models:
            logger.warning(f"Draft model '{draft_model}' not in Ollama")
        if target_model not in models:
            logger.warning(f"Target model '{target_model}' not in Ollama")

        logger.info(
            f"OllamaBackend: draft={draft_model}, target={target_model}"
        )

    def _generate(
        self,
        model: str,
        prompt: str,
        num_predict: int = 1,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        raw: bool = True,
    ) -> dict:
        """Call Ollama generate API."""
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "raw": raw,
                "options": {
                    "temperature": temperature,
                    "top_k": top_k,
                    "top_p": top_p,
                    "num_predict": num_predict,
                },
                "stream": False,
            },
            timeout=120,
        )
        response.raise_for_status()
        return response.json()

    def draft_generate(
        self,
        prompt: str,
        num_tokens: int = 5,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
    ) -> Tuple[str, float]:
        """
        Generate draft tokens using the draft model.

        Returns:
            (draft_text, time_taken_seconds)
        """
        start = time.time()
        data = self._generate(
            self.draft_model,
            prompt,
            num_predict=num_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        elapsed = time.time() - start
        return data.get("response", "").strip(), elapsed

    def target_verify(
        self,
        prefix_prompt: str,
        draft_continuation: str,
    ) -> Tuple[bool, str, float]:
        """
        Verify if draft continuation matches what the target model would generate.

        We ask the target model to continue from the prefix and check if its
        first tokens match the draft's continuation. This gives us an
        acceptance/rejection signal.

        Returns:
            (is_accepted, target_continuation, time_taken)
        """
        start = time.time()

        # Ask target model to generate the same number of tokens
        draft_len = len(draft_continuation.split())
        target_response = self._generate(
            self.target_model,
            prefix_prompt,
            num_predict=max(1, draft_len),
            temperature=0.0,  # deterministic for verification
            top_k=1,  # greedy
            top_p=1.0,
        )
        elapsed = time.time() - start
        target_text = target_response.get("response", "").strip().lower()
        draft_text = draft_continuation.strip().lower()

        # Check if target agrees with draft
        # We consider it "accepted" if the target's output starts with
        # a significant portion of the draft's first token
        draft_first_word = draft_text.split()[0] if draft_text.split() else ""
        target_first_word = target_text.split()[0] if target_text.split() else ""

        is_accepted = draft_first_word == target_first_word
        confidence = 0.9 if is_accepted else 0.1

        return is_accepted, target_text, elapsed

    def target_generate_full(
        self,
        prompt: str,
        max_tokens: int = 256,
    ) -> Tuple[str, float]:
        """
        Full generation using the target model (vanilla mode).
        """
        start = time.time()
        data = self._generate(
            self.target_model,
            prompt,
            num_predict=max_tokens,
            temperature=0.7,
        )
        elapsed = time.time() - start
        return data.get("response", "").strip(), elapsed

    def is_available(self) -> bool:
        """Check if Ollama server is running."""
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return r.status_code == 200
        except:
            return False
