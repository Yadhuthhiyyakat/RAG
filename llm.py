"""Unified generation layer supporting Gemini API and local Ollama fallback."""

from collections.abc import Iterator
import time
from google import genai
from google.genai import types
from google.genai.errors import APIError
import ollama

import config


def is_rate_limit(exc: APIError) -> bool:
    """Return True if the Gemini APIError is an HTTP 429 rate limit."""
    return exc.code == 429 or "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)


def call_with_retry(fn):
    """Call a Gemini SDK function with exponential backoff on HTTP 429 (max 3 tries)."""
    delay = config.INITIAL_BACKOFF_SEC
    for attempt in range(config.MAX_RETRIES):
        try:
            return fn()
        except APIError as exc:
            if is_rate_limit(exc) and attempt < config.MAX_RETRIES - 1:
                time.sleep(delay)
                delay *= 2
                continue
            if is_rate_limit(exc):
                raise RuntimeError("Gemini rate limit (429) exceeded after 3 retries.") from exc
            raise RuntimeError(f"Gemini API error: {exc}") from exc


def _generate_gemini(prompt: str, system: str, stream: bool) -> Iterator[str]:
    """Stream text from Gemini with exponential backoff on HTTP 429 (max 3 tries)."""
    if not config.GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Copy `.env.example` to `.env` and add your key, "
            "or run with `--backend local`."
        )

    client = genai.Client(api_key=config.GEMINI_API_KEY)
    gen_config = types.GenerateContentConfig(
        system_instruction=system or None,
        temperature=0.2,
    )

    if stream:
        delay = config.INITIAL_BACKOFF_SEC
        for attempt in range(config.MAX_RETRIES):
            try:
                for chunk in client.models.generate_content_stream(
                    model=config.GEMINI_MODEL,
                    contents=prompt,
                    config=gen_config,
                ):
                    if chunk.text:
                        yield chunk.text
                return
            except APIError as exc:
                if is_rate_limit(exc) and attempt < config.MAX_RETRIES - 1:
                    time.sleep(delay)
                    delay *= 2
                    continue
                if is_rate_limit(exc):
                    raise RuntimeError("Gemini rate limit (429) exceeded after 3 retries.") from exc
                raise RuntimeError(f"Gemini API error: {exc}") from exc
    else:
        resp = call_with_retry(
            lambda: client.models.generate_content(
                model=config.GEMINI_MODEL,
                contents=prompt,
                config=gen_config,
            )
        )
        if resp.text:
            yield resp.text


def _generate_local(prompt: str, system: str, stream: bool) -> Iterator[str]:
    """Stream text from local Ollama model (qwen2.5:3b with num_ctx=4096)."""
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    options = {"num_ctx": config.LOCAL_NUM_CTX, "temperature": 0.2}
    try:
        if stream:
            for chunk in ollama.chat(
                model=config.LOCAL_MODEL,
                messages=messages,
                stream=True,
                options=options,
            ):
                content = chunk["message"]["content"]
                if content:
                    yield content
        else:
            resp = ollama.chat(
                model=config.LOCAL_MODEL,
                messages=messages,
                stream=False,
                options=options,
            )
            content = resp["message"]["content"]
            if content:
                yield content
    except Exception as exc:
        raise RuntimeError(
            f"Ollama generation failed ({exc}). Ensure Ollama is running "
            f"(`systemctl start ollama`) and `{config.LOCAL_MODEL}` is pulled "
            f"(`ollama pull {config.LOCAL_MODEL}`)."
        ) from exc


def generate(
    prompt: str,
    system: str = "",
    backend: str = "gemini",
    stream: bool = True,
) -> Iterator[str] | str:
    """Generate a response from `gemini` or `local` backend; streams chunks when stream=True."""
    if backend not in {"gemini", "local"}:
        raise ValueError(f"Unsupported backend: {backend!r}. Use 'gemini' or 'local'.")

    iterator = (
        _generate_gemini(prompt, system, stream)
        if backend == "gemini"
        else _generate_local(prompt, system, stream)
    )
    return iterator if stream else "".join(iterator)
