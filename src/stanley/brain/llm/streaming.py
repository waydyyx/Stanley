"""Réponses LLM progressives (streaming) avec repli automatique.

Groq et Ollama sont lus en flux ; les autres fournisseurs retombent sur la
chaîne classique puis le texte est découpé en morceaux pour un affichage et
une parole progressifs.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

import httpx

from ...config import env
from . import providers as p
from .chain import parse_order
from .providers import DEFAULT_GROQ_MODEL

log = logging.getLogger("stanley.brain.streaming")


def _groq_stream_payload(messages: list[dict], client: httpx.AsyncClient, temperature: float, max_tokens: int):
    import os

    model = env("GROQ_MODEL") or os.environ.get("GROQ_MODEL") or DEFAULT_GROQ_MODEL
    key = env("GROQ_API_KEY")
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    return {
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "headers": headers,
        "body": {
            "model": model, "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens, "stream": True,
        },
    }


def _ollama_stream_payload(messages: list[dict], temperature: float, max_tokens: int):
    base = (env("OLLAMA_URL") or "http://127.0.0.1:11434").rstrip("/")
    model = env("OLLAMA_MODEL") or "qwen2.5:7b"
    return {
        "url": f"{base}/api/chat",
        "body": {"model": model, "messages": messages, "stream": True, "options": {"temperature": temperature}},
    }


async def _stream_groq(messages: list[dict], client: httpx.AsyncClient, temperature: float, max_tokens: int) -> AsyncIterator[str]:
    if not env("GROQ_API_KEY"):
        raise p.ProviderUnavailable("groq", "clé absente")
    cfg = _groq_stream_payload(messages, client, temperature, max_tokens)
    async with client.stream("POST", cfg["url"], headers=cfg["headers"], json=cfg["body"], timeout=45.0) as resp:
        if resp.status_code >= 400:
            raise p.ProviderUnavailable("groq", f"HTTP {resp.status_code}")
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if raw == "[DONE]":
                break
            try:
                data = json.loads(raw)
                delta = (data.get("choices") or [{}])[0].get("delta") or {}
                piece = delta.get("content")
                if piece:
                    yield str(piece)
            except Exception:
                continue


async def _stream_ollama(messages: list[dict], client: httpx.AsyncClient, temperature: float, max_tokens: int) -> AsyncIterator[str]:
    cfg = _ollama_stream_payload(messages, temperature, max_tokens)
    async with client.stream("POST", cfg["url"], json=cfg["body"], timeout=60.0) as resp:
        if resp.status_code >= 400:
            raise p.ProviderUnavailable("ollama", f"HTTP {resp.status_code}")
        async for line in resp.aiter_lines():
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                piece = (data.get("message") or {}).get("content")
                if piece:
                    yield str(piece)
            except Exception:
                continue


async def stream_chat(
    messages: list[dict],
    *,
    provider_order: list[str] | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> AsyncIterator[str]:
    """Produit le texte par morceaux ; repli sur la chaîne classique si besoin."""
    order = list(provider_order) if provider_order else parse_order(None)
    temp = float(env("LLM_TEMPERATURE", str(temperature if temperature is not None else 0.4)))
    tokens = int(env("LLM_MAX_TOKENS", str(max_tokens if max_tokens is not None else 700)))
    emitted = False
    async with httpx.AsyncClient() as client:
        for name in order:
            try:
                if name == "groq":
                    agen = _stream_groq(messages, client, temp, tokens)
                elif name == "ollama":
                    agen = _stream_ollama(messages, client, temp, tokens)
                else:
                    continue
                async for piece in agen:
                    if piece:
                        emitted = True
                        yield piece
                if emitted:
                    return
            except Exception as exc:  # noqa: BLE001
                log.info("Streaming %s indisponible : %s", name, exc)
                continue
    # Repli non-stream : la réponse reste progressive côté UI/TTS.
    from .chain import chat_with_fallback

    try:
        reply = await chat_with_fallback(messages)
    except Exception:
        yield "Je ne peux pas répondre pour l'instant : aucun fournisseur LLM n'est disponible."
        return
    text = (reply.text or "").strip()
    if not text:
        yield "Je n'ai rien à dire sur ce point."
        return
    for idx in range(0, len(text), 18):
        yield text[idx : idx + 18]
