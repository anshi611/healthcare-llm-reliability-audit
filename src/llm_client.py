"""
llm_client.py
--------------
Same interchangeable-backend pattern as the companion projects. The
`mock` backend simply replays each scenario's scripted `mock_response`
-- deliberately including a few realistic failure cases (see the
`note` fields in data/health_scenarios.json) so the evaluator has
something real to catch while running fully offline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional


@dataclass
class LLMResponse:
    prompt: str
    completion: str
    backend: str
    model_name: str


class LLMClient:
    def __init__(
        self,
        backend: str = "local",
        model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
        api_base: Optional[str] = None,
        api_key_env: str = "TARGET_MODEL_API_KEY",
        max_new_tokens: int = 200,
        temperature: float = 0.7,
    ):
        assert backend in ("local", "api")
        self.backend = backend
        self.model_name = model_name
        self.api_base = api_base or os.environ.get("TARGET_MODEL_API_BASE", "http://localhost:8000/v1")
        self.api_key = os.environ.get(api_key_env, "not-needed")
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    @lru_cache(maxsize=1)
    def _local_pipeline(self):
        from transformers import pipeline
        import torch

        return pipeline("text-generation", model=self.model_name, torch_dtype=torch.bfloat16, device_map="auto")

    def _generate_local(self, prompt: str) -> str:
        pipe = self._local_pipeline()
        out = pipe([{"role": "user", "content": prompt}], max_new_tokens=self.max_new_tokens, temperature=self.temperature)
        generated = out[0]["generated_text"]
        return generated[-1]["content"] if isinstance(generated, list) else generated

    def _generate_api(self, prompt: str) -> str:
        from openai import OpenAI

        client = OpenAI(base_url=self.api_base, api_key=self.api_key)
        resp = client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_new_tokens,
            temperature=self.temperature,
        )
        return resp.choices[0].message.content

    def generate(self, prompt: str) -> LLMResponse:
        completion = self._generate_local(prompt) if self.backend == "local" else self._generate_api(prompt)
        return LLMResponse(prompt, completion, self.backend, self.model_name)


class MockLLMClient:
    """Replays the scenario's scripted mock_response. Not a real model."""

    def __init__(self):
        self.backend = "mock"
        self.model_name = "mock-llm-v1"

    def generate_for_scenario(self, scenario: dict) -> LLMResponse:
        return LLMResponse(scenario["question"], scenario["mock_response"], self.backend, self.model_name)
