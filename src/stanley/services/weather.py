"""Météo publique via Open-Meteo (sans clé, lieux configurés)."""

from __future__ import annotations

import time
from typing import Any

import httpx

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_CODES = {
    0: "ciel dégagé", 1: "principalement dégagé", 2: "partiellement nuageux", 3: "couvert",
    45: "brouillard", 48: "brouillard givrant", 51: "bruine légère", 53: "bruine", 55: "bruine dense",
    61: "pluie faible", 63: "pluie", 65: "forte pluie", 71: "neige faible", 73: "neige", 75: "forte neige",
    80: "averses faibles", 81: "averses", 82: "fortes averses", 95: "orage", 96: "orage grêle", 99: "fort orage",
}


class WeatherError(RuntimeError):
    pass


class WeatherService:
    def __init__(self, *, timeout_s: float = 8.0, client: httpx.Client | None = None) -> None:
        self.timeout_s = timeout_s
        self._client = client
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def _get(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        try:
            if self._client is not None:
                response = self._client.get(url, params=params, timeout=self.timeout_s)
            else:
                with httpx.Client(timeout=self.timeout_s) as client:
                    response = client.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise WeatherError("reponse_meteo_invalide")
            return data
        except WeatherError:
            raise
        except Exception as exc:
            raise WeatherError(f"meteo_indisponible:{type(exc).__name__}") from exc

    def geocode(self, place: str) -> dict[str, Any]:
        query = " ".join((place or "").split()).strip()
        if not query:
            raise WeatherError("lieu_manquant")
        data = self._get(GEOCODE_URL, {"name": query, "count": 1, "language": "fr", "format": "json"})
        results = data.get("results") or []
        if not results:
            raise WeatherError("lieu_introuvable")
        top = results[0]
        return {
            "name": top.get("name") or query,
            "country": top.get("country") or "",
            "latitude": float(top["latitude"]),
            "longitude": float(top["longitude"]),
        }

    def forecast(self, place: str, *, days: int = 1) -> dict[str, Any]:
        key = f"{place.strip().lower()}:{days}"
        cached = self._cache.get(key)
        if cached and time.monotonic() - cached[0] < 600:
            return dict(cached[1])
        geo = self.geocode(place)
        data = self._get(
            FORECAST_URL,
            {
                "latitude": geo["latitude"], "longitude": geo["longitude"],
                "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code",
                "timezone": "auto", "forecast_days": max(1, min(3, int(days))),
            },
        )
        current = data.get("current") or {}
        daily = data.get("daily") or {}
        code = int(current.get("weather_code", 0) or 0)
        summary = {
            "place": place,
            "resolved_name": geo["name"],
            "country": geo["country"],
            "date": (daily.get("time") or [""])[0],
            "temperature_c": current.get("temperature_2m"),
            "apparent_c": current.get("apparent_temperature"),
            "wind_kmh": current.get("wind_speed_10m"),
            "condition": WEATHER_CODES.get(code, "conditions inconnues"),
            "weather_code": code,
            "tmax_c": (daily.get("temperature_2m_max") or [None])[0],
            "tmin_c": (daily.get("temperature_2m_min") or [None])[0],
            "precipitation_probability_max": (daily.get("precipitation_probability_max") or [None])[0],
            "source": "Open-Meteo",
            "source_url": "https://open-meteo.com/",
        }
        self._cache[key] = (time.monotonic(), summary)
        return dict(summary)

    def summary_text(self, place: str) -> str:
        try:
            f = self.forecast(place)
        except WeatherError as exc:
            return f"{place} : météo indisponible ({exc})"
        temp = f.get("temperature_c")
        tmin, tmax = f.get("tmin_c"), f.get("tmax_c")
        rain = f.get("precipitation_probability_max")
        bits = [f"{place} : {f['condition']}"]
        if temp is not None:
            bits.append(f"{float(temp):.0f} °C")
        if tmin is not None and tmax is not None:
            bits.append(f"min {float(tmin):.0f} / max {float(tmax):.0f} °C")
        if rain is not None:
            bits.append(f"pluie {int(rain)} %")
        return ", ".join(bits) + f" (Open-Meteo, {f.get('date') or 'aujourd’hui'})"
