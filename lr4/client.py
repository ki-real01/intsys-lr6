"""Однократные запросы к локальному llama.cpp и точный подсчёт контекста."""
import json

import httpx


class ContextLimit(Exception):
    """Запрос вместе с зарезервированным выходом не помещается в контекст."""


class LocalModel:
    def __init__(self, base_url, model, context, max_tokens):
        self.http = httpx.Client(base_url=base_url, timeout=180, trust_env=False)
        self.model = model
        self.context = context
        self.max_tokens = max_tokens

    def post(self, path, payload):
        response = self.http.post(path, json=payload)
        response.raise_for_status()
        return response.json()

    def complete(self, messages, tools, seed, temperature, *, schema=None, tool_choice=None, trace):
        conversation = {"messages": messages}
        if tools:
            conversation["tools"] = json.loads(json.dumps(tools, sort_keys=True))
            conversation["tool_choice"] = tool_choice or "auto"
        prompt = self.post("/apply-template", conversation)["prompt"]
        count = len(self.post("/tokenize", {
            "content": prompt, "add_special": True, "parse_special": True,
        })["tokens"])
        trace["estimated_prompt_tokens"] = count
        if count + self.max_tokens > self.context:
            raise ContextLimit(f"{count} + {self.max_tokens} > {self.context}")
        payload = {
            **conversation, "model": self.model, "max_tokens": self.max_tokens,
            "temperature": temperature, "seed": seed, "cache_prompt": True,
        }
        if schema is not None:
            payload["response_format"] = {"type": "json_object", "schema": schema}
        data = self.post("/v1/chat/completions", payload)
        trace["usage"] = data["usage"]
        trace["timings"] = data.get("timings")
        trace["finish_reason"] = data["choices"][0]["finish_reason"]
        return data["choices"][0]["message"]
