"""Teste les fournisseurs LLM configurés dans .env sans jamais afficher les clés.

Usage : .venv\\Scripts\\python.exe scripts\\tester_llm.py [--prompt "..."]
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stanley.brain.llm import ProviderUnavailable, chat_with_fallback  # noqa: E402
from stanley.brain.llm.chain import PROVIDERS  # noqa: E402
from stanley.brain.llm.providers import (  # noqa: E402
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
)
from stanley.config import env, load_env  # noqa: E402


async def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Quelle heure est-il conceptuellement ? Réponds en une phrase.")
    args = parser.parse_args()
    load_env()

    print("Configuration (clés jamais affichées) :")
    print("  groq   :", "clé définie" if env("GROQ_API_KEY") else "clé absente", "| modèle:", env("GROQ_MODEL", DEFAULT_GROQ_MODEL))
    print("  gemini :", "clé définie" if env("GEMINI_API_KEY") else "clé absente", "| modèle:", env("GEMINI_MODEL", DEFAULT_GEMINI_MODEL))
    print("  ollama :", env("OLLAMA_URL", "http://127.0.0.1:11434"), "| modèle:", env("OLLAMA_MODEL") or "désactivé (OLLAMA_MODEL vide)")
    print()

    messages = [
        {"role": "system", "content": "Tu es Stanley, un assistant personnel. Réponds en français, brièvement."},
        {"role": "user", "content": args.prompt},
    ]
    any_ok = False
    for name in ("groq", "gemini", "ollama"):
        try:
            reply = await PROVIDERS[name](messages)
            any_ok = True
            print(f"[OK] {name:<6} ({reply.model}) {reply.latency_ms:6.0f} ms -> {reply.text[:160]!r}")
        except ProviderUnavailable as exc:
            print(f"[KO] {name:<6} {exc}")

    print("\nChaîne avec repli automatique :")
    try:
        reply = await chat_with_fallback(messages)
        print(f"[OK] {reply.provider} ({reply.model}) {reply.latency_ms:.0f} ms")
        print("     " + reply.text[:300].replace("\n", " "))
    except Exception as exc:  # AllProvidersUnavailable
        print(f"[KO] {exc}")
        return 1
    return 0 if any_ok else 2


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
