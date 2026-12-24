"""Synchronisation Google Calendar (lecture et création confirmée uniquement)."""

from __future__ import annotations

import urllib.parse
from typing import Any, Callable

import httpx

from ..config import Settings
from ..security.consent import ConsentManager
from ..security.journal import ActionJournal
from .email_service import GoogleOAuth

CALENDAR_API = "https://www.googleapis.com/calendar/v3/calendars/primary/events"


class CalendarError(RuntimeError):
    pass


class GoogleCalendarService:
    def __init__(
        self,
        settings_provider: Callable[[], Settings],
        oauth: GoogleOAuth,
        consent: ConsentManager,
        journal: ActionJournal,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self.settings_provider = settings_provider
        self.oauth = oauth
        self.consent = consent
        self.journal = journal
        self._client = client

    def status(self) -> dict[str, Any]:
        return {
            "provider": "google_calendar",
            "configured": bool(self.oauth.token()),
            "consent_granted": self.consent.is_granted("google_calendar"),
            "online": True,
            "local_storage": "data/organizer.db",
        }

    def _require(self) -> str:
        if not self.consent.is_granted("google_calendar"):
            raise CalendarError("consentement_requis:google_calendar")
        try:
            return self.oauth.access_token()
        except Exception as exc:  # noqa: BLE001
            raise CalendarError("compte_google_non_connecte") from exc

    def _request(self, method: str, url: str, **kwargs: Any) -> dict[str, Any]:
        token = self._require()
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        try:
            if self._client is not None:
                resp = self._client.request(method, url, headers=headers, timeout=20.0, **kwargs)
            else:
                with httpx.Client(timeout=20.0) as client:
                    resp = client.request(method, url, headers=headers, **kwargs)
            if resp.status_code == 401:
                raise CalendarError("authentification_google_expiree")
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict):
                raise CalendarError("reponse_calendar_invalide")
            return data
        except CalendarError:
            raise
        except Exception as exc:
            raise CalendarError(f"calendar_indisponible:{type(exc).__name__}") from exc

    def list_events(self, *, time_min: str, time_max: str, max_results: int = 20) -> dict[str, Any]:
        params = {
            "timeMin": time_min, "timeMax": time_max, "singleEvents": "true",
            "orderBy": "startTime", "maxResults": max(1, min(50, int(max_results))),
        }
        url = f"{CALENDAR_API}?{urllib.parse.urlencode(params)}"
        data = self._request("GET", url)
        items = []
        for raw in (data.get("items") or [])[: int(max_results)]:
            start_obj = raw.get("start") or {}
            end_obj = raw.get("end") or {}
            items.append({
                "id": raw.get("id"),
                "title": raw.get("summary") or "(sans titre)",
                "start": start_obj.get("dateTime") or start_obj.get("date") or "",
                "end": end_obj.get("dateTime") or end_obj.get("date") or "",
                "location": raw.get("location") or "",
            })
        self.journal.log("calendar_list", metadata={"count": len(items)})
        return {"ok": True, "items": items, "count": len(items)}

    def create_event(self, *, title: str, start_iso: str, end_iso: str, confirmed: bool = False) -> dict[str, Any]:
        if not confirmed:
            raise CalendarError("confirmation_requise:creer_evenement_google")
        body = {
            "summary": " ".join((title or "").split())[:200],
            "start": {"dateTime": start_iso},
            "end": {"dateTime": end_iso},
        }
        data = self._request("POST", CALENDAR_API, json=body)
        self.journal.log("calendar_create", metadata={"count": 1})
        return {"ok": True, "id": data.get("id"), "title": body["summary"], "start": start_iso}
