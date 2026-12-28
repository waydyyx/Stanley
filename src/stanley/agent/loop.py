"""Boucle raisonnement → outil → observation → réponse du cerveau LLM.

Protocole portable entre Groq, Gemini et Ollama (sans dépendre du function
calling natif de chaque API) : le modèle répond soit du texte naturel, soit un
JSON strict ``{"tool": "nom", "args": {...}, "say": "..."}``. Chaque outil est
exécuté par le code, son résultat JSON est renvoyé au modèle, et la boucle
continue jusqu'à une réponse naturelle ou la limite d'outils configurée.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from ..config import AgentSettings
from .tools import AgentContext, ToolRegistry


@dataclass
class AgentResult:
    text: str
    provider: str | None = None
    model: str | None = None
    latency_ms: float = 0.0
    steps: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    interrupted: bool = False
    data: dict[str, Any] = field(default_factory=dict)


_RE_LEAKED_TOOL_RESULT = re.compile(r"\[R[ée]sultat\s+outil\b", re.I)


def _compact_tool_result(tool: str, result: Any, max_chars: int = 3500) -> str:
    """Résume les résultats volumineux (ex. scène 3D de 350+ objets) pour éviter les 413/429."""
    payload = result
    if isinstance(result, dict):
        compact = dict(result)
        st = compact.get("state")
        if isinstance(st, dict):
            compact["state"] = {
                "scene": st.get("scene"),
                "mode": st.get("mode"),
                "selected_id": st.get("selected_id"),
                "object_count": len(st.get("objects") or []),
                "light_count": len(st.get("lights") or []),
            }
        children = compact.get("children")
        if isinstance(children, list) and len(children) > 5:
            compact.pop("children", None)
            compact["children_count"] = len(children)
        objects = compact.get("objects")
        if isinstance(objects, list) and len(objects) > 25:
            roots = [o for o in objects if isinstance(o, dict) and o.get("parent_id") is None]
            pool = roots if roots else [o for o in objects if isinstance(o, dict)]
            compact["objects"] = [
                {k: o[k] for k in ("id", "name", "kind", "position", "template") if k in o}
                for o in pool[:25]
            ]
            compact["total_objects"] = len(objects)
        payload = compact
    text = json.dumps(payload, ensure_ascii=False, default=str)
    if len(text) > max_chars:
        return text[:max_chars] + "... (tronqué)"
    return text


def _strip_fences(text: str) -> str:
    raw = (text or "").strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", raw, flags=re.S | re.I)
    return m.group(1).strip() if m else raw


def parse_agent_output(text: str) -> tuple[str, str | None, dict[str, Any]]:
    """Retourne (say, tool, args). ``tool`` vaut None pour une réponse finale."""
    raw = _strip_fences(text)
    data: Any = None
    try:
        data = json.loads(raw)
    except Exception:
        decoder = json.JSONDecoder()
        start = raw.find("{")
        while start >= 0:
            try:
                value, _ = decoder.raw_decode(raw[start:])
                if isinstance(value, dict):
                    data = value
                    break
            except Exception:
                pass
            start = raw.find("{", start + 1)
    if not isinstance(data, dict):
        return raw, None, {}
    say = ""
    for key in ("say", "text", "reply", "final", "message", "reponse"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            say = value.strip()
            break
        if value is not None and not isinstance(value, (dict, list)) and key in ("say", "final"):
            say = str(value).strip()
            break
    tool = None
    args: Any = {}
    for key in ("tool", "outil", "tool_name"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            tool = value.strip()
            break
    if tool is None:
        fn = data.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            tool = fn["name"].strip()
            args = fn.get("arguments", fn.get("args", {})) or {}
        elif isinstance(fn, str) and fn.strip():
            tool = fn.strip()
    if tool is not None:
        for key in ("args", "arguments", "parametres", "parameters", "params"):
            if key in data:
                args = data.get(key)
                break
        if args is None:
            args = {}
        if isinstance(args, str):
            try:
                parsed = json.loads(args)
                args = parsed if isinstance(parsed, dict) else {}
            except Exception:
                args = {}
        if not isinstance(args, dict):
            args = {}
        tool = re.sub(r"\(\)\s*$", "", tool).strip()
        if not tool:
            tool = None
    if tool is None:
        if say:
            return say, None, {}
        # JSON sans champ texte ni outil : on renvoie le texte brut.
        return raw, None, {}
    return say, tool, args


def _cfg_from(source: Any) -> AgentSettings:
    if isinstance(source, AgentSettings):
        return source
    cfg = getattr(source, "agent", None)
    return cfg if isinstance(cfg, AgentSettings) else AgentSettings()


class StanleyAgent:
    def __init__(
        self,
        registry: ToolRegistry,
        llm_chat: Callable[..., Awaitable[Any]],
        *,
        settings_provider: Callable[[], Any] | None = None,
        logger: logging.Logger | None = None,
        is_cancelled: Callable[[], bool] | None = None,
        event_cb: Callable[[dict], None] | None = None,
        skill_store: Any | None = None,
        learning: Any | None = None,
        self_improve: Any | None = None,
    ) -> None:
        self.registry = registry
        self.ctx: AgentContext = registry.ctx
        self.llm_chat = llm_chat
        self.settings_provider = settings_provider or (lambda: self.ctx.agent_settings())
        self.log = logger or logging.getLogger("stanley.agent")
        self.is_cancelled = is_cancelled or self.ctx.cancel_event.is_set
        self.event_cb = event_cb
        self.skill_store = skill_store
        self.learning = learning
        self.self_improve = self_improve

    # ------------------------------------------------------------ prompt
    def _system_prompt(self, mode: str, extra: str = "") -> str:
        base = (
            "Tu es Stanley, un assistant personnel incarné dans une caméra motorisée EMEET PIXY. "
            "Tu parles français, naturellement, avec une personnalité curieuse, légèrement taquine, "
            "capable d'humour et d'honnêteté. Réponds à l'oral en 1 à 3 phrases, sans listes, sans "
            "markdown, sans émojis. Ne dis jamais « Objet détecté : ... » ni de formulation robotique.\n"
            "Tu PEUX percevoir et agir grâce aux outils ci-dessous. Tu es le cerveau : choisis toi-même "
            "les outils adaptés, dans l'ordre utile, puis observe les résultats avant de conclure.\n\n"
            "OUTILS DISPONIBLES :\n"
            f"{self.registry.catalog()}\n\n"
            "FORMAT DE RÉPONSE :\n"
            "- Pour appeler un outil, réponds UNIQUEMENT un JSON valide : "
            '{"tool": "nom_outil", "args": {...}, "say": "courte pensée facultative"}.\n'
            "- Après chaque appel, le résultat arrive dans un message [Résultat outil ...]. "
            "Tu peux appeler un autre outil, ou répondre à l'utilisateur.\n"
            "- Pour parler à l'utilisateur, réponds en texte naturel (ou {\"say\": \"...\"}).\n\n"
            "RÈGLES DE COMPORTEMENT :\n"
            "- N'invente jamais un détail visuel non observé ; en cas de doute, dis-le simplement.\n"
            "- La mémoire visuelle donne une piste et une dernière position : ce n'est jamais une preuve "
            "actuelle. Vérifie par inspect_environment / look_at_object avant d'affirmer où est un objet.\n"
            "- Si un objet est introuvable après recherche, dis honnêtement que tu n'as pas de confirmation.\n"
            "- Pour regarder un objet cité, utilise look_at_object puis, après l'observation, "
            "look_at_user pour revenir vers l'utilisateur si la conversation continue.\n"
            "- Si le doigt pointé est ambigu, demande à l'utilisateur lequel il désigne.\n"
            "- Pour une demande de déplacement explicite (« regarde à gauche »), utilise move_camera puis "
            "inspect_environment.\n"
            "- Pour voir de plus près, centre l'objet et utilise zoom_in si disponible, sans prétendre "
            "toujours que le zoom a fonctionné.\n"
            "- Ne prétends jamais avoir bougé, zoomé ou mémorisé si l'outil a renvoyé une erreur.\n"
            "- Ne dis jamais que l'utilisateur est bien centré si look_at_user renvoie ok=False ou centered=False.\n"
            "- Ne recopie jamais un message [Résultat outil ...] dans ta réponse.\n"
            "- Pour éclairer la scène 3D (lumière, lampe, éclairage, soleil éclairant), utilise add_light/update_light, pas une simple sphère.\n"
            "- Pour créer un modèle 3D détaillé (objet, décor, paysage, bâtiment, créature), utilise TOUJOURS generate_3d_model (ComfyUI TRELLIS.2) avec un prompt anglais descriptif au style anime/manga cel-shaded (Blue Protocol: Star Resonance en priorité, Wuthering Waves, Genshin Impact) sauf si l'utilisateur demande réaliste ; n'utilise create_procedural_model que pour un croquis rapide ou si generate_3d_model échoue.\n"
            "- Pour une remarque spontanée, évite le bavardage inutile et les répétitions.\n"
        )
        if mode == "chat":
            base += (
                "- Tu es en interaction avec l'utilisateur : ne lance pas d'exploration autonome. "
                "Réponds d'abord à sa demande ; tu peux regarder ce dont il parle puis revenir à lui.\n"
            )
        if extra:
            base += "\n" + extra.strip() + "\n"
        return base

    # -------------------------------------------------------------- boucle
    async def run(
        self,
        user_text: str,
        *,
        history: list[dict[str, Any]] | None = None,
        mode: str = "chat",
        max_tool_calls: int | None = None,
        system_extra: str = "",
    ) -> AgentResult:
        cfg = _cfg_from(self.settings_provider())
        domain = "dialogue"
        applied_ep_ids: list[int] = []
        dynamic_parts: list[str] = [system_extra] if system_extra else []
        if self.learning is not None:
            try:
                from ..learning.engine import infer_domain

                domain = infer_domain(user_text)
            except Exception:
                domain = "dialogue"
        if mode == "chat" and self.skill_store is not None:
            try:
                skill_block = self.skill_store.match_prompt_block(user_text)
                if skill_block:
                    dynamic_parts.append(skill_block)
            except Exception:
                pass
        if mode == "chat" and self.learning is not None:
            try:
                lessons_block, applied_ep_ids = self.learning.recall_lessons(user_text, domain=domain)
                if lessons_block:
                    dynamic_parts.append(lessons_block)
            except Exception:
                pass

        async def _call_llm(msgs: list[dict[str, str]]) -> Any:
            if self.learning is not None:
                try:
                    if self.learning.has_provider_stats(domain):
                        raw_src = self.settings_provider()
                        ai_cfg = getattr(raw_src, "ai", None)
                        base_order = list(getattr(ai_cfg, "provider_order", None) or []) or None
                        order = self.learning.recommended_provider_order(domain, base_order=base_order)
                        return await self.llm_chat(msgs, provider_order=order, logger=self.log)
                except TypeError:
                    pass
                except Exception:
                    pass
            return await self.llm_chat(msgs, logger=self.log)

        def _finalize(res: AgentResult) -> AgentResult:
            failed = [tc for tc in res.tool_calls if not tc.get("ok")]
            ok_turn = (
                len(failed) == 0
                and not res.data.get("leaked_tool_result")
                and not res.data.get("tool_limit_reached")
            )
            if self.learning is not None:
                try:
                    if len(failed) >= 2:
                        self.learning.record_episode(
                            user_text,
                            f"Éviter l'échec répété de {failed[-1]['name']} ({failed[-1].get('error')})",
                            domain=domain,
                            failure_kind="tool_double_error",
                        )
                    if res.provider:
                        self.learning.record_provider_outcome(
                            res.provider,
                            domain,
                            ok=ok_turn,
                            latency_ms=res.latency_ms,
                        )
                except Exception:
                    pass
            res.data.setdefault("domain", domain)
            if applied_ep_ids:
                res.data["applied_episode_ids"] = applied_ep_ids
            return res

        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._system_prompt(mode, "\n\n".join(dynamic_parts))}
        ]
        for item in history or []:
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_text})

        t0 = time.perf_counter()
        last_provider: str | None = None
        last_model: str | None = None

        # Agent désactivé : conversation LLM simple, aucun outil.
        if not cfg.enabled:
            reply = await _call_llm(messages)
            last_provider, last_model = getattr(reply, "provider", None), getattr(reply, "model", None)
            return _finalize(
                AgentResult(
                    text=str(getattr(reply, "text", "") or "").strip() or "Je n'ai rien à dire, bizarre.",
                    provider=last_provider,
                    model=last_model,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    steps=1,
                )
            )

        limit = cfg.max_tool_steps if max_tool_calls is None else int(max_tool_calls)
        limit = max(0, min(int(limit), 12))
        tool_calls: list[dict[str, Any]] = []
        steps = 0
        leak_retried = False

        for _ in range(limit + 2):
            if self.is_cancelled():
                return self._interrupted(t0, last_provider, last_model, steps, tool_calls)
            reply = await _call_llm(messages)
            steps += 1
            last_provider = getattr(reply, "provider", last_provider)
            last_model = getattr(reply, "model", last_model)
            raw_text = str(getattr(reply, "text", "") or "")
            say, tool, args = parse_agent_output(raw_text)

            if tool is None:
                if _RE_LEAKED_TOOL_RESULT.search(say):
                    if not leak_retried:
                        leak_retried = True
                        messages.append({"role": "assistant", "content": raw_text})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "Ne recopie jamais [Résultat outil ...]. "
                                    "Si tu dois agir, réponds UNIQUEMENT en JSON "
                                    '{"tool": "nom_outil", "args": {...}}. '
                                    "Sinon réponds naturellement en 1 à 2 phrases en français."
                                ),
                            }
                        )
                        continue
                    return _finalize(
                        AgentResult(
                            text="Je n'ai pas réussi à exécuter correctement l'action demandée. Peux-tu reformuler ?",
                            provider=last_provider,
                            model=last_model,
                            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                            steps=steps,
                            tool_calls=tool_calls,
                            data={"mode": mode, "leaked_tool_result": True},
                        )
                    )
                return _finalize(
                    AgentResult(
                        text=say.strip() or "Je n'ai rien à dire, bizarre.",
                        provider=last_provider,
                        model=last_model,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                        steps=steps,
                        tool_calls=tool_calls,
                        data={"mode": mode},
                    )
                )

            if len(tool_calls) >= limit:
                final = say.strip() or "J'ai atteint la limite d'actions ; je m'arrête là."
                return _finalize(
                    AgentResult(
                        text=final,
                        provider=last_provider,
                        model=last_model,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                        steps=steps,
                        tool_calls=tool_calls,
                        data={"mode": mode, "tool_limit_reached": True, "requested_tool": tool},
                    )
                )

            if self.is_cancelled():
                return self._interrupted(t0, last_provider, last_model, steps, tool_calls)

            tool_start = time.perf_counter()
            # Les outils peuvent faire des appels VLM HTTP/bloquants : hors boucle asyncio.
            result = await asyncio.to_thread(self.registry.execute, tool, args)
            if result.get("error") == "annule" or self.is_cancelled():
                return self._interrupted(t0, last_provider, last_model, steps, tool_calls)

            record = {
                "name": tool,
                "args": args,
                "ok": bool(result.get("ok", True)),
                "error": result.get("error"),
                "duration_ms": round((time.perf_counter() - tool_start) * 1000.0, 1),
            }
            tool_calls.append(record)
            if not record["ok"] and self.self_improve is not None:
                try:
                    self.self_improve.record_failure(
                        "agent_tool",
                        str(record["error"] or "echec_outil"),
                        user_text=user_text,
                        tool=tool,
                    )
                except Exception:
                    pass
            self.log.info("Outil agent %s(%s) → ok=%s", tool, args, record["ok"])
            if self.event_cb is not None:
                try:
                    self.event_cb(
                        {
                            "type": "agent_tool",
                            "tool": tool,
                            "args": args,
                            "ok": record["ok"],
                            "error": record["error"],
                            "duration_ms": record["duration_ms"],
                        }
                    )
                except Exception:
                    pass
            messages.append({"role": "assistant", "content": raw_text})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"[Résultat outil {tool}] "
                        f"{_compact_tool_result(tool, result)}\n"
                        "Continue : appelle un autre outil si nécessaire, sinon réponds naturellement "
                        "à l'utilisateur."
                    ),
                }
            )

        return _finalize(
            AgentResult(
                text="Je n'ai pas réussi à conclure dans le nombre d'actions prévu.",
                provider=last_provider,
                model=last_model,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                steps=steps,
                tool_calls=tool_calls,
                data={"mode": mode, "tool_limit_reached": True},
            )
        )

    def _interrupted(
        self,
        t0: float,
        provider: str | None,
        model: str | None,
        steps: int,
        tool_calls: list[dict[str, Any]],
    ) -> AgentResult:
        return AgentResult(
            text="Arrêt d'urgence activé : action interrompue.",
            provider=provider,
            model=model,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            steps=steps,
            tool_calls=tool_calls,
            interrupted=True,
            data={"interrupted": True},
        )
