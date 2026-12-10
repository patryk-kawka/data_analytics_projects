"""Funkcje do pobierania danych statystycznych z API GUS Bank Danych Lokalnych (BDL)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

BDL_BASE_URL = "https://bdl.stat.gov.pl/api/v1"
DEFAULT_USER_AGENT = "SupermarketSpatialAnalysis/1.0 (Python; GUS BDL client)"


DEFAULT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def get_bdl_api_key(
    api_key: str | None = None,
    env_path: str | Path | None = None,
) -> str | None:
    """Zwraca klucz GUS BDL API z parametru, pliku .env lub zmiennej środowiskowej."""
    if api_key is not None:
        cleaned = api_key.strip()
        return cleaned or None

    resolved_env_path = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    if resolved_env_path.exists():
        try:
            from dotenv import dotenv_values

            file_value = (dotenv_values(resolved_env_path).get("BDL_API_KEY") or "").strip()
            if file_value:
                return file_value
        except ImportError:
            pass

    env_value = (os.getenv("BDL_API_KEY") or "").strip()
    return env_value or None


def _build_headers(api_key: str | None = None) -> dict[str, str]:
    resolved_key = get_bdl_api_key(api_key)
    headers = {
        "Accept": "application/json",
        "User-Agent": DEFAULT_USER_AGENT,
    }
    if resolved_key:
        headers["X-ClientId"] = resolved_key
    return headers


def _get_json_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 30,
    max_retries: int = 6,
    base_backoff: float = 2.0,
) -> dict[str, Any]:
    """Wykonuje żądanie GET do BDL API z obsługą limitów HTTP 429 i błędów 5xx."""
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            response = session.get(
                url,
                params=params,
                headers=headers,
                timeout=timeout,
            )

            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    wait_seconds = float(retry_after)
                else:
                    wait_seconds = base_backoff * (2 ** (attempt - 1))
                print(
                    f"[BDL] HTTP 429 (limit zapytań) — próba {attempt}/{max_retries}, "
                    f"czekam {wait_seconds:.1f}s..."
                )
                time.sleep(wait_seconds)
                continue

            content_type = response.headers.get("Content-Type", "")
            if "text/html" in content_type.lower() and "zablokowana" in response.text.lower():
                raise PermissionError(
                    "GUS BDL API tymczasowo zablokowało zapytania (WAF / limit bezpieczeństwa). "
                    "Zarejestruj bezpłatny klucz API (zmienna środowiskowa BDL_API_KEY / X-ClientId) "
                    "na https://api.stat.gov.pl/Home/BdlApi lub odczekaj i zwiększ parametr delay."
                )

            if response.status_code in {500, 502, 503, 504}:
                wait_seconds = base_backoff * attempt
                print(
                    f"[BDL] HTTP {response.status_code} — próba {attempt}/{max_retries}, "
                    f"czekam {wait_seconds:.1f}s..."
                )
                time.sleep(wait_seconds)
                continue

            response.raise_for_status()
            return response.json()
        except PermissionError:
            raise
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            wait_seconds = base_backoff * attempt
            print(
                f"[BDL] Błąd zapytania ({exc}) — próba {attempt}/{max_retries}, "
                f"czekam {wait_seconds:.1f}s..."
            )
            time.sleep(wait_seconds)

    raise RuntimeError(
        f"Nie udało się pobrać danych z BDL API ({url}) po {max_retries} próbach."
    ) from last_error


def bdl_id_to_teryt(bdl_id: pd.Series, level: int) -> pd.Series:
    """Konwertuje 12-znakowy kod jednostki BDL na kod TERYT zgodny z poziomem podziału.

    Struktura ID BDL: MM WW RRR PP GG T
    - level 2 (województwa): WW (2 znaki)
    - level 5 (powiaty):     WWPP (4 znaki, zgodne z JPT_KOD_JE w granice_powiatow.gpkg)
    - level 6 (gminy):       WWPPGGT (7 znaków, zgodne z JPT_KOD_JE w granice_gmin.gpkg)
    """
    ids = bdl_id.astype("string")
    if level == 2:
        return ids.str[2:4]
    if level == 5:
        return ids.str[2:4] + ids.str[7:9]
    if level == 6:
        return ids.str[2:4] + ids.str[7:12]
    return ids


def search_bdl_variables(
    query: str,
    level: int | None = None,
    fetch_all_pages: bool = True,
    api_key: str | None = None,
    page_size: int = 100,
    delay: float = 0.25,
) -> pd.DataFrame:
    """Wyszukuje zmienne w GUS BDL API z obsługą pełnej paginacji i filtracją po poziomie."""
    headers = _build_headers(api_key)
    url: str | None = f"{BDL_BASE_URL}/variables/search"
    params: dict[str, Any] | None = {"name": query, "page-size": page_size}
    results: list[dict[str, Any]] = []

    with requests.Session() as session:
        while url:
            payload = _get_json_with_retry(session, url, params=params, headers=headers)
            results.extend(payload.get("results", []))
            if not fetch_all_pages:
                break
            url = payload.get("links", {}).get("next")
            params = None
            if url:
                time.sleep(delay)

    if not results:
        return pd.DataFrame(
            columns=["id", "subjectId", "n1", "n2", "n3", "level", "measureUnitName"]
        )

    df = pd.DataFrame(results)
    keep_cols = [
        c
        for c in ["id", "subjectId", "n1", "n2", "n3", "level", "measureUnitName"]
        if c in df.columns
    ]
    df = df[keep_cols]
    if level is not None and "level" in df.columns:
        df = df[df["level"] >= level].reset_index(drop=True)
    return df


def fetch_bdl_variable(
    var_id: int,
    year: int,
    level: int = 6,
    col_name: str | None = None,
    api_key: str | None = None,
    page_size: int = 100,
    delay: float = 0.25,
) -> pd.DataFrame:
    """Pobiera jedną zmienną z GUS BDL API dla wybranego roku i poziomu jednostek."""
    headers = _build_headers(api_key)
    value_col = col_name or f"var_{var_id}"
    url: str | None = f"{BDL_BASE_URL}/data/by-variable/{var_id}"
    params: dict[str, Any] | None = {
        "unit-level": level,
        "year": year,
        "page-size": page_size,
    }
    rows: list[dict[str, Any]] = []

    with requests.Session() as session:
        while url:
            payload = _get_json_with_retry(session, url, params=params, headers=headers)
            for item in payload.get("results", []):
                values = item.get("values") or []
                val = values[0].get("val") if values else None
                rows.append(
                    {
                        "bdl_id": str(item["id"]),
                        "nazwa": item["name"],
                        value_col: val,
                    }
                )
            url = payload.get("links", {}).get("next")
            params = None
            if url:
                time.sleep(delay)

    if not rows:
        return pd.DataFrame(columns=["bdl_id", "teryt", "nazwa", value_col])

    df = pd.DataFrame(rows)
    df["teryt"] = bdl_id_to_teryt(df["bdl_id"], level=level)
    return df[["bdl_id", "teryt", "nazwa", value_col]]


def fetch_bdl_dataset(
    variables: dict[str, int],
    year: int,
    level: int = 6,
    output_path: str | Path | None = None,
    force_refresh: bool = False,
    api_key: str | None = None,
    page_size: int = 100,
    delay: float = 0.6,
) -> pd.DataFrame:
    """Pobiera zestaw zmiennych z GUS BDL, łączy je po jednostce i zapisuje do Parquet.

    Parametry
    ---------
    variables : dict[str, int]
        Mapowanie {nazwa_kolumny: id_zmiennej_bdl}.
    year : int
        Rok danych statystycznych.
    level : int
        Poziom agregacji BDL (6 = gminy, 5 = powiaty, 2 = województwa).
    output_path : str | Path | None
        Opcjonalna ścieżka do pliku Parquet służącego jako lokalny cache.
    force_refresh : bool
        Jeśli True, wymusza ponowne pobranie z API nawet gdy istnieje plik cache.
    """
    cache_path = Path(output_path) if output_path is not None else None
    merged: pd.DataFrame | None = None

    if cache_path is not None and cache_path.exists() and not force_refresh:
        cached = pd.read_parquet(cache_path)
        same_year = "rok" in cached.columns and (cached["rok"] == year).all()
        if same_year:
            missing_vars = {
                col: vid for col, vid in variables.items() if col not in cached.columns
            }
            if not missing_vars:
                return cached
            merged = cached
            variables_to_fetch = missing_vars
        else:
            variables_to_fetch = variables
    else:
        variables_to_fetch = variables

    for col_name, var_id in variables_to_fetch.items():
        print(f"[BDL] Pobieram: {col_name} (var_id={var_id}, rok={year}, level={level})...")
        part = fetch_bdl_variable(
            var_id=var_id,
            year=year,
            level=level,
            col_name=col_name,
            api_key=api_key,
            page_size=page_size,
            delay=delay,
        )
        if merged is None:
            merged = part
            merged["rok"] = year
        else:
            merged = merged.merge(
                part,
                on=["bdl_id", "teryt"],
                how="outer",
                suffixes=("", "_new"),
            )
            if "nazwa_new" in merged.columns:
                merged["nazwa"] = merged["nazwa"].combine_first(merged["nazwa_new"])
                merged = merged.drop(columns=["nazwa_new"])
            merged["rok"] = year

        merged["bdl_id"] = merged["bdl_id"].astype("string")
        merged["teryt"] = merged["teryt"].astype("string")

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            merged.to_parquet(
                cache_path, engine="pyarrow", index=False, compression="snappy"
            )

    if merged is None:
        return pd.DataFrame(columns=["bdl_id", "teryt", "nazwa", "rok"])

    return merged
