"""Funkcje do pobierania danych o supermarketach z Overpass API (OpenStreetMap)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import requests

DEFAULT_OVERPASS_URLS: tuple[str, ...] = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)

DEFAULT_USER_AGENT = "SupermarketSpatialAnalysis/1.0 (Python; data analysis)"


def build_supermarkets_query(
    brands: Sequence[str],
    area_iso: str = "PL",
    shop_types: Sequence[str] = ("supermarket", "hypermarket"),
    timeout: int = 300,
) -> str:
    """Buduje zapytanie Overpass QL dla wybranych sieci sklepów w zadanym kraju."""
    brand_pattern = "|".join(brands)
    shop_pattern = "|".join(shop_types)

    return f"""
[out:json][timeout:{timeout}];

area["ISO3166-1"="{area_iso}"][admin_level=2]->.target_area;

(
    nwr["shop"~"^({shop_pattern})$"]
       ["brand"~"{brand_pattern}",i]
       (area.target_area);

    nwr["shop"~"^({shop_pattern})$"]
       ["name"~"{brand_pattern}",i]
       (area.target_area);
);

out center tags;
""".strip()


def fetch_overpass_json(
    query: str,
    urls: Sequence[str] = DEFAULT_OVERPASS_URLS,
    timeout: int = 300,
    max_retries: int = 3,
    retry_delay: float = 5.0,
    user_agent: str = DEFAULT_USER_AGENT,
) -> dict[str, Any]:
    """Wysyła zapytanie do Overpass API z rotacją mirrorów i ponawianiem po błędach."""
    headers = {
        "User-Agent": user_agent,
        "Accept": "application/json",
    }
    last_error: Exception | None = None

    with requests.Session() as session:
        for attempt in range(1, max_retries + 1):
            for url in urls:
                try:
                    response = session.post(
                        url,
                        data={"data": query},
                        headers=headers,
                        timeout=timeout,
                    )
                    if response.status_code in {429, 502, 503, 504}:
                        raise requests.HTTPError(
                            f"Tymczasowy błąd HTTP {response.status_code} z {url}",
                            response=response,
                        )
                    response.raise_for_status()

                    if not response.text.strip():
                        raise ValueError(f"Pusta odpowiedź z serwera {url}")

                    payload = response.json()
                    if "elements" not in payload:
                        raise ValueError(
                            f"Odpowiedź z {url} nie zawiera klucza 'elements': "
                            f"{list(payload.keys())}"
                        )
                    return payload
                except (requests.RequestException, ValueError) as exc:
                    last_error = exc
                    wait_seconds = retry_delay * attempt
                    print(
                        f"[Overpass] Próba {attempt}/{max_retries} dla {url} nie powiodła się: "
                        f"{exc}. Kolejna próba za {wait_seconds:.0f}s..."
                    )
                    time.sleep(wait_seconds)

    raise RuntimeError(
        f"Nie udało się pobrać danych z Overpass API po {max_retries} próbach."
    ) from last_error


def parse_overpass_elements(payload: dict[str, Any]) -> pd.DataFrame:
    """Przetwarza surowy JSON z Overpass API do płaskiej tabeli pandas.DataFrame."""
    rows: list[dict[str, Any]] = []
    for element in payload.get("elements", []):
        tags = element.get("tags")
        if not tags:
            continue

        center = element.get("center") or {}
        lat = element.get("lat")
        lon = element.get("lon")
        if lat is None:
            lat = center.get("lat")
        if lon is None:
            lon = center.get("lon")

        rows.append(
            {
                "osm_id": element.get("id"),
                "type": element.get("type"),
                "lat": lat,
                "lon": lon,
                "shop": tags.get("shop"),
                "name": tags.get("name"),
                "brand": tags.get("brand"),
                "addr:street": tags.get("addr:street"),
                "addr:housenumber": tags.get("addr:housenumber"),
                "addr:postcode": tags.get("addr:postcode"),
                "addr:city": tags.get("addr:city"),
            }
        )

    return pd.DataFrame(rows)


def fetch_supermarkets_osm(
    brands: Sequence[str],
    output_path: str | Path | None = None,
    force_refresh: bool = False,
    area_iso: str = "PL",
    shop_types: Sequence[str] = ("supermarket", "hypermarket"),
    urls: Sequence[str] = DEFAULT_OVERPASS_URLS,
    timeout: int = 300,
    max_retries: int = 3,
) -> pd.DataFrame:
    """Pobiera dane o supermarketach z Overpass API z lokalnym cache'owaniem w Parquet."""
    cache_path = Path(output_path) if output_path is not None else None
    if cache_path is not None and cache_path.exists() and not force_refresh:
        return pd.read_parquet(cache_path)

    query = build_supermarkets_query(
        brands=brands,
        area_iso=area_iso,
        shop_types=shop_types,
        timeout=timeout,
    )
    payload = fetch_overpass_json(
        query=query,
        urls=urls,
        timeout=timeout,
        max_retries=max_retries,
    )
    df = parse_overpass_elements(payload)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, engine="pyarrow", index=False, compression="snappy")

    return df
