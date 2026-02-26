from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

import requests
from langchain.tools import tool


def _geocode_place(place: str) -> Optional[dict[str, Any]]:
    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": place, "format": "json", "limit": 1},
            headers={"User-Agent": "langgraph-personal-assistant/1.0"},
            timeout=12,
        )
        resp.raise_for_status()
        data = resp.json()
        if not data:
            return None
        return data[0]
    except Exception:
        return None


@tool
def estimate_travel_time(
    origin: str,
    destination: str,
    departure_time_iso: str,
    mode: str = "driving",
) -> str:
    """
    Estimate travel time in minutes between origin and destination.
    Uses OpenStreetMap geocoding and OSRM routing for driving.
    """
    mode = mode.lower().strip()
    if mode not in {"driving"}:
        return "Only driving mode is currently supported."

    origin_geo = _geocode_place(origin)
    dest_geo = _geocode_place(destination)
    if not origin_geo or not dest_geo:
        return "Could not geocode origin/destination. Travel estimate unavailable."

    try:
        route_url = (
            "https://router.project-osrm.org/route/v1/driving/"
            f"{origin_geo['lon']},{origin_geo['lat']};{dest_geo['lon']},{dest_geo['lat']}"
        )
        route_resp = requests.get(route_url, params={"overview": "false"}, timeout=12)
        route_resp.raise_for_status()
        payload = route_resp.json()
        routes = payload.get("routes", [])
        if not routes:
            return "No route found for the given origin and destination."

        seconds = routes[0].get("duration", 0)
        minutes = round(seconds / 60)
        return (
            f"Estimated driving time from '{origin}' to '{destination}' near {departure_time_iso}: "
            f"{minutes} minutes."
        )
    except Exception as e:  # noqa: BLE001
        return f"Travel-time lookup failed: {e}"


@tool
def check_weather_risk(location: str, event_time_iso: str) -> str:
    """
    Check weather risk around event time for an event location.
    Returns a short risk summary based on precipitation and wind.
    """
    geo = _geocode_place(location)
    if not geo:
        return "Could not geocode location for weather check."

    lat = geo.get("lat")
    lon = geo.get("lon")
    if not lat or not lon:
        return "Missing coordinates for weather check."

    try:
        event_dt = datetime.fromisoformat(event_time_iso)
        day = event_dt.date().isoformat()
        weather_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "precipitation_probability,windspeed_10m",
                "timezone": "auto",
                "start_date": day,
                "end_date": day,
            },
            timeout=12,
        )
        weather_resp.raise_for_status()
        payload = weather_resp.json()
        hourly = payload.get("hourly", {})
        times = hourly.get("time", [])
        probs = hourly.get("precipitation_probability", [])
        wind = hourly.get("windspeed_10m", [])

        if not times or not probs or not wind:
            return "Weather data unavailable for this time."

        target_hour = event_dt.replace(minute=0, second=0, microsecond=0).isoformat()
        idx = 0
        for i, t in enumerate(times):
            if t[:13] == target_hour[:13]:
                idx = i
                break

        rain_prob = probs[idx]
        wind_speed = wind[idx]

        risk = "low"
        if rain_prob >= 60 or wind_speed >= 40:
            risk = "high"
        elif rain_prob >= 35 or wind_speed >= 25:
            risk = "medium"

        return (
            f"Weather risk at '{location}' around {event_time_iso}: {risk}. "
            f"Precipitation probability={rain_prob}%, wind={wind_speed} km/h."
        )
    except Exception as e:  # noqa: BLE001
        return f"Weather lookup failed: {e}"
