"""Bus d'événements thread-safe entre le cœur (threads vision/audio) et le serveur.

Les producteurs peuvent publier depuis n'importe quel thread ; les abonnés
(WebSocket de l'interface) reçoivent les événements dans la boucle asyncio.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from typing import Any


class EventBus:
    def __init__(self, history: int = 100) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._history: deque[dict[str, Any]] = deque(maxlen=history)

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def publish(self, event: dict[str, Any]) -> None:
        event = {"ts": int(time.time() * 1000), **event}
        with self._lock:
            self._history.append(event)
            loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._dispatch, event)
        except RuntimeError:
            pass

    def _dispatch(self, event: dict[str, Any]) -> None:
        with self._lock:
            queues = list(self._subscribers)
        for q in queues:
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                # Abonné trop lent : on jette le plus ancien pour garder le temps réel.
                try:
                    q.get_nowait()
                    q.put_nowait(event)
                except Exception:
                    pass

    def subscribe(self, maxsize: int = 256) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=maxsize)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def recent(self, n: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._history)[-n:]


bus = EventBus()
