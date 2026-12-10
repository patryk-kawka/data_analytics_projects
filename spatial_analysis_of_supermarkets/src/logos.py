"""Pobieranie i wczytywanie logotypów sieci supermarketów na potrzeby map Folium."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from typing import Mapping

import requests
from PIL import Image

USER_AGENT = "SpatialSupermarketsAnalysis/1.0 (https://github.com/local; data-analytics)"

# Źródła oficjalnych ikon / logotypów (kolejność preferencji: Wikimedia / wysoka rozdzielczość ikon)
BRAND_LOGO_SOURCES: dict[str, list[str]] = {
    "Biedronka": [
        "https://en.wikipedia.org/wiki/Special:FilePath/Biedronka_logo.svg?width=128",
        "https://pl.wikipedia.org/wiki/Special:FilePath/Logo_Biedronka.svg?width=128",
        "https://icon.horse/icon/biedronka.pl",
        "https://www.google.com/s2/favicons?domain=biedronka.pl&sz=128",
    ],
    "Lidl": [
        "https://commons.wikimedia.org/wiki/Special:FilePath/Lidl-Logo.svg?width=128",
        "https://www.google.com/s2/favicons?domain=lidl.pl&sz=128",
    ],
    "Kaufland": [
        "https://commons.wikimedia.org/wiki/Special:FilePath/Kaufland_Logo.svg?width=128",
        "https://icon.horse/icon/kaufland.pl",
        "https://www.google.com/s2/favicons?domain=kaufland.de&sz=128",
    ],
    "Auchan": [
        "https://icon.horse/icon/auchan.pl",
        "https://commons.wikimedia.org/wiki/Special:FilePath/Auchan_Retail_logo.svg?width=128",
        "https://www.google.com/s2/favicons?domain=auchan.fr&sz=128",
    ],
    "Dino": [
        "https://www.google.com/s2/favicons?domain=marketdino.pl&sz=128",
        "https://icon.horse/icon/marketdino.pl",
    ],
}


def _normalize_png_icon(raw_bytes: bytes, size: int = 64) -> bytes:
    """Konwertuje obrazek do kwadratowego PNG RGBA z zachowaniem proporcji (padding)."""
    img = Image.open(BytesIO(raw_bytes)).convert("RGBA")
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
    target = size - 8
    scale = min(target / max(img.width, 1), target / max(img.height, 1))
    new_w = max(1, int(round(img.width * scale)))
    new_h = max(1, int(round(img.height * scale)))
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    offset = ((size - new_w) // 2, (size - new_h) // 2)
    canvas.paste(img, offset, img)
    out = BytesIO()
    canvas.save(out, format="PNG", optimize=True)
    return out.getvalue()


def _fallback_svg_data_uri(brand: str, color: str) -> str:
    """Tworzy lekką wektorową ikonę zastępczą (offline fallback), gdyby zabrakło pliku PNG."""
    initials = brand[0].upper()
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        f'<circle cx="32" cy="32" r="30" fill="{color}" stroke="#ffffff" stroke-width="4"/>'
        f'<text x="32" y="42" text-anchor="middle" font-family="Arial,sans-serif" '
        f'font-size="30" font-weight="bold" fill="#ffffff">{initials}</text>'
        f"</svg>"
    )
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def download_brand_logos(
    logos_dir: Path,
    brands: list[str] | None = None,
    force: bool = False,
    size: int = 64,
    timeout: int = 12,
) -> dict[str, Path]:
    """Pobiera i zapisuje lokalne logotypy PNG dla wskazanych sieci supermarketów."""
    logos_dir.mkdir(parents=True, exist_ok=True)
    target_brands = brands or list(BRAND_LOGO_SOURCES.keys())
    saved: dict[str, Path] = {}
    headers = {"User-Agent": USER_AGENT}

    for brand in target_brands:
        path = logos_dir / f"{brand.lower()}.png"
        if path.exists() and not force:
            saved[brand] = path
            continue

        urls = BRAND_LOGO_SOURCES.get(brand, [])
        for url in urls:
            try:
                resp = requests.get(url, headers=headers, timeout=timeout)
                if resp.status_code == 200 and len(resp.content) > 200:
                    png_bytes = _normalize_png_icon(resp.content, size=size)
                    path.write_bytes(png_bytes)
                    saved[brand] = path
                    break
            except Exception:
                continue

    return saved


def load_brand_logo_data_uris(
    logos_dir: Path,
    brand_colors: Mapping[str, str],
) -> dict[str, str]:
    """Zwraca słownik {brand: data_uri} gotowy do osadzenia w CSS/HTML (raz na markę)."""
    uris: dict[str, str] = {}
    for brand, color in brand_colors.items():
        png_path = logos_dir / f"{brand.lower()}.png"
        svg_path = logos_dir / f"{brand.lower()}.svg"
        if png_path.exists():
            b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
            uris[brand] = f"data:image/png;base64,{b64}"
        elif svg_path.exists():
            b64 = base64.b64encode(svg_path.read_bytes()).decode("ascii")
            uris[brand] = f"data:image/svg+xml;base64,{b64}"
        else:
            uris[brand] = _fallback_svg_data_uri(brand, color)
    return uris


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    out_dir = project_root / "assets" / "logos"
    result = download_brand_logos(out_dir, force=True)
    for name, file_path in result.items():
        print(f"OK: {name} -> {file_path} ({file_path.stat().st_size} B)")
