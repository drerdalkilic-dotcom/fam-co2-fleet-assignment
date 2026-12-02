"""Airport coordinates, time zones and great-circle helpers."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from openap import nav
from timezonefinder import TimezoneFinder

# Airports whose ICAO code is not "K" + IATA code.
ICAO_OVERRIDES = {"SJU": "TJSJ", "STT": "TIST", "STX": "TISX", "HNL": "PHNL",
                  "OGG": "PHOG", "KOA": "PHKO", "LIH": "PHLI", "ANC": "PANC",
                  "FAI": "PAFA", "GUM": "PGUM"}
_tf = TimezoneFinder()


@lru_cache(maxsize=None)
def airport(iata: str) -> dict:
    icao = ICAO_OVERRIDES.get(iata, "K" + iata)
    a = nav.airport(icao)
    if a is None:
        raise KeyError(f"No coordinates for airport {iata} ({icao}); add it to ICAO_OVERRIDES.")
    return {"lat": float(a["lat"]), "lon": float(a["lon"]),
            "tz": _tf.timezone_at(lat=float(a["lat"]), lng=float(a["lon"]))}


def gc_points(lat1, lon1, lat2, lon2, n=10):
    """n points along the great circle (excluding the ends) and the local track bearing."""
    p1, l1, p2, l2 = map(np.radians, (lat1, lon1, lat2, lon2))
    d = 2 * np.arcsin(np.sqrt(np.sin((p2 - p1) / 2) ** 2 +
                              np.cos(p1) * np.cos(p2) * np.sin((l2 - l1) / 2) ** 2))
    f = (np.arange(n) + 0.5) / n
    A = np.sin((1 - f) * d) / np.sin(d)
    B = np.sin(f * d) / np.sin(d)
    x = A * np.cos(p1) * np.cos(l1) + B * np.cos(p2) * np.cos(l2)
    y = A * np.cos(p1) * np.sin(l1) + B * np.cos(p2) * np.sin(l2)
    z = A * np.sin(p1) + B * np.sin(p2)
    lat = np.arctan2(z, np.sqrt(x ** 2 + y ** 2))
    lon = np.arctan2(y, x)
    # bearing from each point toward the destination
    brg = np.arctan2(np.sin(l2 - lon) * np.cos(p2),
                     np.cos(lat) * np.sin(p2) - np.sin(lat) * np.cos(p2) * np.cos(l2 - lon))
    return np.degrees(lat), np.degrees(lon), brg
