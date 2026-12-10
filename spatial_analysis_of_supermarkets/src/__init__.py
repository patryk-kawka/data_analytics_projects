"""Moduły do pobierania surowych danych z Overpass API (OSM) oraz GUS BDL API."""

from .bdl import (
    bdl_id_to_teryt,
    fetch_bdl_dataset,
    fetch_bdl_variable,
    get_bdl_api_key,
    search_bdl_variables,
)
from .osm import (
    DEFAULT_OVERPASS_URLS,
    build_supermarkets_query,
    fetch_overpass_json,
    fetch_supermarkets_osm,
    parse_overpass_elements,
)

__all__ = [
    "DEFAULT_OVERPASS_URLS",
    "bdl_id_to_teryt",
    "build_supermarkets_query",
    "fetch_bdl_dataset",
    "fetch_bdl_variable",
    "fetch_overpass_json",
    "fetch_supermarkets_osm",
    "get_bdl_api_key",
    "parse_overpass_elements",
    "search_bdl_variables",
]
