"""Chaîne LLM avec repli automatique : Groq → Gemini → Ollama (par défaut).

Un fournisseur absent, sans clé, limité (HTTP 429) ou en panne est ignoré et
Stanley passe au suivant sans interrompre l'utilisateur.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

import httpx

from ...config import env
from . import providers as p

ProviderFn = Callable[..., Awaitable[p.LLMReply]]

PROVIDERS: dict[str, ProviderFn] = {
    "groq": p.chat_groq,
    "gemini": p.chat_gemini,
    "ollama": p.chat_ollama,
}

DEFAULT_ORDER = ("groq", "gemini", "ollama")

log = logging.getLogger("stanley.brain.llm")


class AllProvidersUnavailable(RuntimeError):
    """Aucun fournisseur LLM n'a pu répondre."""


def parse_order(value: str | None) -> list[str]:
    raw = value if value is not None else env("LLM_PROVIDER_ORDER", "")
    if not raw.strip():
        return list(DEFAULT_ORDER)
    seen: list[str] = []
    for part in raw.split(","):
        name = part.strip().lower()
        if name in PROVIDERS and name not in seen:
            seen.append(name)
    return seen or list(DEFAULT_ORDER)


async def chat_with_fallback(
    messages: list[dict],
    provider_order: list[str] | None = None,
    *,
    logger: logging.Logger | None = None,
    **kwargs: object,
) -> p.LLMReply:
    """Essaie chaque fournisseur dans l'ordre et renvoie la première réponse."""
    log_ = logger or log
    order = list(provider_order) if provider_order else parse_order(None)
    failures: list[str] = []
    async with httpx.AsyncClient() as client:
        for name in order:
            fn = PROVIDERS.get(name)
            if fn is None:
                failures.append(f"{name}: inconnu")
                continue
            try:
                reply = await fn(messages, client=client, **kwargs)  # type: ignore[arg-type]
            except p.ProviderUnavailable as exc:
                failures.append(str(exc))
                log_.warning("Fournisseur %s indisponible : %s", name, exc.reason)
                continue
            if failures:
                log_.info("Repli LLM réussi sur %s (%s ms)", reply.provider, reply.latency_ms)
            return reply
    raise AllProvidersUnavailable("Aucun fournisseur LLM disponible — " + " | ".join(failures))
