"""Fournisseurs LLM gratuits de Stanley.

- ``groq``   : API compatible OpenAI, rapide, palier gratuit (clé GROQ_API_KEY).
- ``gemini`` : Google AI Studio, palier gratuit (clé GEMINI_API_KEY).
- ``ollama`` : modèle local 100 % gratuit et hors ligne (OLLAMA_URL/OLLAMA_MODEL).

Toutes les fonctions partagent le format de messages « OpenAI » :
``[{"role": "system" | "user" | "assistant", "content": "..."}]``.
Aucune clé n'est jamais journalisée ni renvoyée dans les erreurs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

from ...config import env

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


@dataclass
class LLMReply:
    text: str
    provider: str
    model: str
    latency_ms: float


class ProviderUnavailable(RuntimeError):
    """Le fournisseur n'est pas configuré ou n'a pas pu répondre."""

    def __init__(self, provider: str, reason: str) -> None:
        super().__init__(f"{provider}: {reason}")
        self.provider = provider
        self.reason = reason


def _error_detail(response: httpx.Response) -> str:
    """Extrait un message d'erreur court sans jamais exposer la requête."""
    try:
        body = response.json()
        err = body.get("error", body)
        if isinstance(err, dict):
            return str(err.get("message") or err.get("status") or "")[:180]
        return str(err)[:180]
    except Exception:
        return response.text[:180]


async def _post_json(
    client: httpx.AsyncClient,
    url: str,
    payload: dict,
    *,
    headers: dict[str, str] | None = None,
    provider: str,
    timeout: float,
) -> dict:
    try:
        response = await client.post(url, headers=headers, json=payload, timeout=timeout)
    except httpx.TimeoutException as exc:
        raise ProviderUnavailable(provider, "délai dépassé") from exc
    except httpx.HTTPError as exc:
        raise ProviderUnavailable(provider, f"réseau indisponible ({type(exc).__name__})") from exc
    if response.status_code != 200:
        detail = _error_detail(response)
        raise ProviderUnavailable(provider, f"HTTP {response.status_code} {detail}".strip())
    try:
        return response.json()
    except Exception as exc:
        raise ProviderUnavailable(provider, "réponse illisible") from exc


# --------------------------------------------------------------------- Groq
async def chat_groq(
    messages: list[dict],
    model: str | None = None,
    *,
    client: httpx.AsyncClient | None = None,
    temperature: float = 0.4,
    max_tokens: int = 700,
) -> LLMReply:
    key = env("GROQ_API_KEY")
    if not key:
        raise ProviderUnavailable("groq", "clé absente")
    model = model or env("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {"Authorization": f"Bearer {key}"}
    t0 = time.perf_counter()
    own = client is None
    client = client or httpx.AsyncClient()
    try:
        data = await _post_json(client, GROQ_URL, payload, headers=headers, provider="groq", timeout=45.0)
    finally:
        if own:
            await client.aclose()
    try:
        text = (data["choices"][0]["message"].get("content") or "").strip()
    except Exception:
        text = ""
    if not text:
        raise ProviderUnavailable("groq", "réponse vide")
    return LLMReply(text, "groq", model, round((time.perf_counter() - t0) * 1000, 1))


# ------------------------------------------------------------------- Gemini
def _gemini_payload(messages: list[dict], temperature: float, max_tokens: int) -> dict:
    system_parts = [m["content"] for m in messages if m.get("role") == "system"]
    contents: list[dict] = []
    for message in messages:
        role = message.get("role")
        if role == "system":
            continue
        contents.append(
            {
                "role": "model" if role == "assistant" else "user",
                "parts": [{"text": message.get("content", "")}],
            }
        )
    payload: dict = {
        "contents": contents,
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
    }
    if system_parts:
        payload["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}
    return payload


async def chat_gemini(
    messages: list[dict],
    model: str | None = None,
    *,
    client: httpx.AsyncClient | None = None,
    temperature: float = 0.4,
    max_tokens: int = 700,
) -> LLMReply:
    key = env("GEMINI_API_KEY")
    if not key:
        raise ProviderUnavailable("gemini", "clé absente")
    model = model or env("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    payload = _gemini_payload(messages, temperature, max_tokens)
    headers = {"x-goog-api-key": key}
    t0 = time.perf_counter()
    own = client is None
    client = client or httpx.AsyncClient()
    try:
        data = await _post_json(
            client, GEMINI_URL.format(model=model), payload, headers=headers, provider="gemini", timeout=45.0
        )
    finally:
        if own:
            await client.aclose()
    text = ""
    try:
        candidates = data.get("candidates") or []
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts).strip()
        if not text:
            reason = (data.get("promptFeedback") or {}).get("blockReason", "")
            if candidates and candidates[0].get("finishReason"):
                reason = reason or str(candidates[0]["finishReason"])
            raise ProviderUnavailable("gemini", f"réponse vide ({reason})" if reason else "réponse vide")
    except ProviderUnavailable:
        raise
    except Exception:
        text = ""
    if not text:
        raise ProviderUnavailable("gemini", "réponse vide")
    return LLMReply(text, "gemini", model, round((time.perf_counter() - t0) * 1000, 1))


# ------------------------------------------------------------------- Ollama
async def chat_ollama(
    messages: list[dict],
    model: str | None = None,
    *,
    client: httpx.AsyncClient | None = None,
    temperature: float = 0.4,
    timeout: float = 120.0,
) -> LLMReply:
    base_url = env("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    model = model or env("OLLAMA_MODEL", "")
    if not model:
        raise ProviderUnavailable("ollama", "OLLAMA_MODEL vide")
    options: dict = {"temperature": temperature}
    try:
        options["num_ctx"] = int(env("OLLAMA_NUM_CTX", "8192") or 8192)
    except ValueError:
        pass
    payload: dict = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": options,
        # Garde le modèle en VRAM entre deux échanges (sinon Ollama le décharge
        # après 5 min et le rechargement coûte ~30 s).
        "keep_alive": env("OLLAMA_KEEP_ALIVE", "30m") or "30m",
    }
    # Les modèles « thinking » (qwen3, qwen3.5…) sont beaucoup plus lents avec
    # leur réflexion interne ; pour un assistant vocal on la désactive par défaut.
    think_pref = env("OLLAMA_THINK", "0").strip().lower()
    if think_pref in {"1", "true", "yes", "on"}:
        payload["think"] = True
    elif think_pref in {"0", "false", "no", "off"}:
        payload["think"] = False
    t0 = time.perf_counter()
    own = client is None
    client = client or httpx.AsyncClient()
    try:
        try:
            data = await _post_json(
                client, f"{base_url}/api/chat", payload, provider="ollama", timeout=timeout
            )
        except ProviderUnavailable as exc:
            if "think" in payload and "HTTP 400" in exc.reason:
                payload.pop("think", None)
                data = await _post_json(
                    client, f"{base_url}/api/chat", payload, provider="ollama", timeout=timeout
                )
            else:
                raise
    finally:
        if own:
            await client.aclose()
    text = ((data.get("message") or {}).get("content") or "").strip()
    if not text:
        raise ProviderUnavailable("ollama", "réponse vide")
    return LLMReply(text, "ollama", model, round((time.perf_counter() - t0) * 1000, 1))
