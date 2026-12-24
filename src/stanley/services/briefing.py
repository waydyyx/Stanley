"""Briefing matin : météo, rendez-vous, tâches et e-mails importants."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any, Callable

from ..config import Settings
from .organizer import Organizer, OrganizerError, iso, parse_dt
from .weather import WeatherError, WeatherService


class BriefingService:
    def __init__(
        self,
        settings_provider: Callable[[], Settings],
        organizer: Organizer,
        weather: WeatherService,
        *,
        notes_store: Any = None,
        email_service: Any = None,
    ) -> None:
        self.settings_provider = settings_provider
        self.organizer = organizer
        self.weather = weather
        self.notes_store = notes_store
        self.email_service = email_service

    def build(self, now: datetime | None = None) -> dict[str, Any]:
        """Construit le briefing à la demande ou à l'heure choisie."""
        cfg = self.settings_provider()
        moment = (now or datetime.now().astimezone()).astimezone()
        date_label = moment.strftime("%d/%m/%Y")
        parts: list[str] = [f"Bonjour. Nous sommes le {date_label}."]
        data: dict[str, Any] = {"date": date_label, "source": "local", "sections": {}}

        if cfg.agenda.briefing_weather and cfg.weather.enabled:
            weather_lines = []
            for place in cfg.agenda.weather_locations[:5]:
                try:
                    f = self.weather.forecast(place)
                    weather_lines.append(
                        {
                            "place": place,
                            "condition": f["condition"],
                            "temperature_c": f.get("temperature_c"),
                            "tmin_c": f.get("tmin_c"),
                            "tmax_c": f.get("tmax_c"),
                            "precipitation_probability_max": f.get("precipitation_probability_max"),
                            "source": f["source"],
                            "date": f.get("date"),
                        }
                    )
                except WeatherError as exc:
                    weather_lines.append({"place": place, "error": str(exc)})
            data["sections"]["weather"] = weather_lines
            if weather_lines:
                bits = []
                for item in weather_lines:
                    if item.get("error"):
                        bits.append(f"{item['place']}: indisponible")
                    else:
                        t = item.get("temperature_c")
                        temp = f" {float(t):.0f} °C" if t is not None else ""
                        bits.append(f"{item['place']}: {item['condition']}{temp}")
                parts.append("Météo : " + " ; ".join(bits) + ".")

        if cfg.agenda.enabled:
            day_end = moment + timedelta(days=1)
            events = self.organizer.list_events(start=iso(moment), end=iso(day_end), limit=10)
            data["sections"]["events"] = events
            if events:
                ev_bits = [f"{e['title']} à {parse_dt(e['start_iso']).strftime('%H:%M')}" for e in events[:5]]
                parts.append("Agenda : " + " ; ".join(ev_bits) + ".")
            else:
                parts.append("Agenda : rien de prévu dans les 24 heures.")

            reminders = self.organizer.list_reminders()[:5]
            data["sections"]["reminders"] = reminders
            if reminders:
                parts.append("Rappels : " + " ; ".join(r["text"] for r in reminders) + ".")

            if cfg.agenda.briefing_tasks and self.notes_store is not None:
                tasks: list[str] = []
                try:
                    notes = self.notes_store.list_notes(limit=20)
                except Exception:
                    notes = []
                for note in notes:
                    content = str(note.get("content") or "")
                    for line in re.split(r"[\n;]+", content):
                        clean = re.sub(r"^\s*[-*•]\s*", "", line).strip()
                        if clean and re.search(r"\b(il faut|à faire|a faire|todo|tâche|tache|prévoir|penser à)\b", clean, re.I):
                            tasks.append(clean[:140])
                data["sections"]["tasks"] = tasks[:5]
                if tasks:
                    parts.append("Tâches : " + " ; ".join(tasks[:5]) + ".")
        else:
            data["sections"]["events"] = []
            data["sections"]["reminders"] = []
            data["sections"]["tasks"] = []
            if cfg.agenda.briefing_agenda:
                parts.append("Agenda désactivé dans les réglages.")

        if cfg.email.enabled and cfg.agenda.briefing_emails and self.email_service is not None:
            try:
                summary = self.email_service.important_summary(limit=3)
                data["sections"]["emails"] = summary
                if summary.get("configured") is False:
                    parts.append("E-mails : compte Gmail non configuré.")
                elif summary.get("items"):
                    parts.append("E-mails importants : " + " ; ".join(i["subject"] for i in summary["items"]) + ".")
                else:
                    parts.append("E-mails : rien d'important à signaler.")
            except Exception as exc:
                data["sections"]["emails"] = {"error": str(exc)}
                parts.append("E-mails : consultation indisponible.")
        else:
            data["sections"]["emails"] = {"enabled": False}

        text = " ".join(parts)
        data["text"] = text
        return {"ok": True, "text": text, **data}

    def is_due(self, now: datetime | None = None) -> bool:
        cfg = self.settings_provider().agenda
        if not (cfg.enabled and cfg.morning_briefing_enabled):
            return False
        moment = (now or datetime.now().astimezone()).astimezone()
        return moment.strftime("%H:%M") == (cfg.morning_time or "07:30")[:5]
