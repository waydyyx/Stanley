"""Recherche web DuckDuckGo sans clé : résultats courts, sourcés et datés."""

from __future__ import annotations

import html
import re
import urllib.parse
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Any, Callable

import httpx

from ..config import Settings
from ..security.consent import ConsentManager
from ..security.journal import ActionJournal

DUCKDUCKGO_HTML = "https://html.duckduckgo.com/html/"


class WebSearchError(RuntimeError):
    pass


class _ResultParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._mode: str | None = None
        self._current: dict[str, str] = {}
        self._depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr = {k: (v or "") for k, v in attrs}
        cls = attr.get("class", "")
        if tag == "a" and "result__a" in cls:
            self._mode = "title"
            self._current = {"title": "", "url": attr.get("href", ""), "snippet": ""}
            self._depth = 1
        elif self._mode == "title" and tag == "a":
            self._depth += 1
        elif self._mode is None and "result__snippet" in cls:
            self._mode = "snippet"
            self._depth = 1
            if not self._current.get("title"):
                self._current = {"title": "", "url": "", "snippet": ""}
        elif self._mode == "snippet" and tag in ("div", "a", "span"):
            self._depth += 1

    def handle_endtag(self, tag: str) -> None:
        if self._mode is None:
            return
        self._depth -= 1
        if self._depth <= 0:
            if self._mode == "title" and self._current.get("title"):
                self.results.append(self._current)
                self._current = {}
            elif self._mode == "snippet":
                if self.results:
                    self.results[-1]["snippet"] = " ".join(self._current.get("snippet", "").split())[:320]
                self._current = {}
            self._mode = None

    def handle_data(self, data: str) -> None:
        if self._mode == "title":
            self._current["title"] = (self._current.get("title", "") + " " + data).strip()
        elif self._mode == "snippet":
            self._current["snippet"] = self._current.get("snippet", "") + data


def _clean_url(raw: str) -> str:
    url = html.unescape(raw or "").strip()
    if url.startswith("//"):
        url = "https:" + url
    if "duckduckgo.com/l/" in url:
        parsed = urllib.parse.urlparse(url)
        target = urllib.parse.parse_qs(parsed.query).get("uddg", [""])[0]
        if target:
            url = urllib.parse.unquote(target)
    return url


class WebSearchService:
    def __init__(
        self,
        settings_provider: Callable[[], Settings],
        consent: ConsentManager,
        journal: ActionJournal,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self.settings_provider = settings_provider
        self.consent = consent
        self.journal = journal
        self._client = client

    def _cfg(self):
        return self.settings_provider().web_search

    def status(self) -> dict[str, Any]:
        cfg = self._cfg()
        return {
            "enabled": cfg.enabled,
            "provider": "duckduckgo",
            "consent_granted": self.consent.is_granted("web_search"),
            "max_results": cfg.max_results,
        }

    def search(self, query: str, *, authorized: bool = False, max_results: int | None = None) -> dict[str, Any]:
        cfg = self._cfg()
        if not cfg.enabled:
            raise WebSearchError("recherche_web_desactivee")
        q = " ".join((query or "").split()).strip()
        if not q or len(q) > 300:
            raise WebSearchError("requete_invalide")
        if not authorized:
            raise WebSearchError("consentement_requis:web_search")
        limit = max(1, min(cfg.max_results, int(max_results or cfg.max_results)))
        try:
            if self._client is not None:
                resp = self._client.post(DUCKDUCKGO_HTML, data={"q": q}, timeout=cfg.timeout_s)
            else:
                with httpx.Client(timeout=cfg.timeout_s) as client:
                    resp = client.post(DUCKDUCKGO_HTML, data={"q": q})
            resp.raise_for_status()
            body = resp.text
        except Exception as exc:
            raise WebSearchError(f"recherche_indisponible:{type(exc).__name__}") from exc
        parser = _ResultParser()
        parser.feed(body)
        fetched = datetime.now(timezone.utc).date().isoformat()
        items: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw in parser.results:
            url = _clean_url(raw.get("url", ""))
            if not url.startswith(("http://", "https://")) or url in seen:
                continue
            seen.add(url)
            title = html.unescape(raw.get("title", "")).strip()
            snippet = html.unescape(raw.get("snippet", "")).strip()
            if not title:
                continue
            items.append(
                {
                    "title": title[:200],
                    "url": url[:600],
                    "domain": urllib.parse.urlparse(url).netloc,
                    "snippet": snippet,
                    "published_date": None,
                    "fetched_date": fetched,
                }
            )
            if len(items) >= limit:
                break
        self.journal.log("web_search", metadata={"count": len(items)})
        return {
            "ok": True,
            "query": q,
            "provider": "DuckDuckGo",
            "fetched_date": fetched,
            "results": items,
            "uncertain": not items,
            "note": "Résultats non datés lorsque la source ne fournit pas de date ; date de consultation indiquée.",
        }

    @staticmethod
    def format_short(query: str, data: dict[str, Any], *, max_items: int = 3) -> str:
        results = data.get("results") or []
        if not results:
            return f"Je n'ai pas trouvé de résultat fiable pour « {query} ». Je préfère le dire plutôt qu'inventer."
        lines = [f"Recherche « {query} » :"]
        for idx, item in enumerate(results[:max_items], 1):
            date = item.get("published_date") or f"consulté le {item.get('fetched_date')}"
            snippet = (item.get("snippet") or "").strip()
            short = (snippet[:180] + "…") if len(snippet) > 180 else snippet
            lines.append(f"{idx}. {item['title']} — {short} ({item['domain']}, {date})")
        lines.append("Ces informations proviennent du web et peuvent être incomplètes.")
        return " ".join(lines)
