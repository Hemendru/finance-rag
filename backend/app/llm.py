"""One interface for GPT / Hugging Face / Gemini / Claude / local (OpenAI-compatible) models."""
import json
import logging
import re
import time
from functools import lru_cache

from .config import settings


class LLM:
    def __init__(self):
        self.provider = settings.llm_provider.lower()
        self.last_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def _model_for(self, provider: str) -> str:
        if provider == "huggingface":
            return settings.huggingface_model
        if provider == "openai":
            return "gpt-4o-mini"
        if provider == "anthropic":
            return "claude-sonnet-5-5"
        if provider == "local":
            return "llama3.1"
        if provider == "gemini":
            return settings.llm_model or "gemini-3.5-flash-lite"
        return settings.llm_model or "gpt-4o-mini"

    def _complete_once(self, provider: str, system: str, user: str,
                       json_mode: bool = False, max_tokens: int = 1500) -> str:
        p = provider.lower()
        model = self._model_for(p)

        if p in ("openai", "huggingface", "local"):
            from openai import OpenAI
            if p == "openai":
                client = OpenAI(api_key=settings.openai_api_key)
            elif p == "huggingface":
                client = OpenAI(api_key=settings.huggingface_api_key,
                                base_url=settings.huggingface_base_url)
            else:
                client = OpenAI(api_key="local", base_url=settings.local_llm_base_url)
            kw = {"response_format": {"type": "json_object"}} if json_mode and p in ("openai", "huggingface") else {}
            r = client.chat.completions.create(
                model=model, temperature=0, max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **kw)
            text = r.choices[0].message.content or ""
            usage = getattr(r, "usage", None)
            if usage:
                self._set_usage(getattr(usage, "prompt_tokens", 0), getattr(usage, "completion_tokens", 0))
            else:
                self._estimate_usage(system, user, text)
            return text

        if p == "anthropic":
            from anthropic import Anthropic
            r = Anthropic(api_key=settings.anthropic_api_key).messages.create(
                model=model, max_tokens=max_tokens, system=system,
                messages=[{"role": "user", "content": user}])
            text = "".join(b.text for b in r.content if b.type == "text")
            usage = getattr(r, "usage", None)
            if usage:
                self._set_usage(getattr(usage, "input_tokens", 0), getattr(usage, "output_tokens", 0))
            else:
                self._estimate_usage(system, user, text)
            return text

        if p == "gemini":
            from google import genai
            from google.genai import types
            cfg = types.GenerateContentConfig(
                system_instruction=system, temperature=0,
                response_mime_type="application/json" if json_mode else None)
            client = genai.Client(api_key=settings.google_api_key)
            last_error = None
            r = None
            for attempt in range(3):
                try:
                    r = client.models.generate_content(
                        model=model, contents=user, config=cfg)
                    break
                except Exception as exc:
                    message = str(exc)
                    last_error = exc
                    if "503" not in message and "429" not in message:
                        raise
                    if attempt < 2:
                        time.sleep(2 ** attempt)
            if r is None:
                raise last_error
            text = r.text or ""
            usage = getattr(r, "usage_metadata", None)
            if usage:
                self._set_usage(getattr(usage, "prompt_token_count", 0), getattr(usage, "candidates_token_count", 0))
            else:
                self._estimate_usage(system, user, text)
            return text

        raise ValueError(f"Unknown LLM_PROVIDER: {p}")

    def complete(self, system: str, user: str, json_mode: bool = False, max_tokens: int = 1500) -> str:
        providers = [self.provider]
        providers.extend(p.strip().lower() for p in settings.llm_fallback_providers.split(",") if p.strip())
        available = {
            "openai": bool(settings.openai_api_key),
            "huggingface": bool(settings.huggingface_api_key),
            "gemini": bool(settings.google_api_key),
            "anthropic": bool(settings.anthropic_api_key),
            "local": True,
        }
        last_error = None
        failures = []
        for provider in dict.fromkeys(providers):
            if not available.get(provider, False):
                failures.append(f"{provider}: API key or server not configured")
                continue
            try:
                return self._complete_once(provider, system, user, json_mode, max_tokens)
            except Exception as exc:
                last_error = exc
                failures.append(f"{provider}: {str(exc).strip().replace(chr(10), ' ')[:300]}")
                logging.warning("LLM provider %s failed: %s", provider, exc)
        detail = "; ".join(failures) or "No LLM providers configured"
        raise RuntimeError(f"All configured LLM providers failed — {detail}") from last_error

    def complete_json(self, system: str, user: str) -> dict:
        return parse_json(self.complete(system, user, json_mode=True))

    def _set_usage(self, prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
        prompt = int(prompt_tokens or 0)
        completion = int(completion_tokens or 0)
        self.last_usage = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }

    def _estimate_usage(self, system: str, user: str, text: str) -> None:
        prompt_tokens = max(1, (len(system) + len(user) + 3) // 4)
        completion_tokens = max(1, (len(text) + 3) // 4)
        self._set_usage(prompt_tokens, completion_tokens)


def parse_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        return json.loads(m.group(0)) if m else {}


@lru_cache(maxsize=1)
def get_llm() -> LLM:
    return LLM()
