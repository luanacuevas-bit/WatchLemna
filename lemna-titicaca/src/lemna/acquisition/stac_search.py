"""Búsqueda remota de escenas Sentinel-2 L2A mediante STAC API."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from lemna.config import DateRangeConfig, DownloadConfig
from lemna.logging_utils import get_logger

logger = get_logger(__name__)


def search_s2_items(
    bbox_wgs84: Sequence[float],
    date_range: DateRangeConfig,
    download_cfg: DownloadConfig,
) -> list[Any]:
    """Consulta el catálogo STAC de Planetary Computer sin descargar rasters.

    Parameters
    ----------
    bbox_wgs84 : Sequence of float
        Caja delimitadora ``[min_lon, min_lat, max_lon, max_lat]`` en EPSG:4326.
    date_range : DateRangeConfig
        Rango de fechas ISO 8601 ``(start_date, end_date)``.
    download_cfg : DownloadConfig
        Configuración de endpoint STAC, colección y nubosidad máxima.

    Returns
    -------
    list
        Ítems STAC ordenados cronológicamente.
    """
    import planetary_computer
    import pystac_client

    catalog = pystac_client.Client.open(
        download_cfg.stac_api_url,
        modifier=planetary_computer.sign_inplace,
    )
    search = catalog.search(
        collections=[download_cfg.collection],
        bbox=list(bbox_wgs84),
        datetime=f"{date_range.start_date}/{date_range.end_date}",
        query={"eo:cloud_cover": {"lt": download_cfg.cloud_cover_max_pct}},
    )
    items = sorted(search.items(), key=lambda item: item.datetime)
    logger.info(
        "STAC devolvió %d escenas entre %s y %s (nubes < %.1f %%)",
        len(items),
        date_range.start_date,
        date_range.end_date,
        download_cfg.cloud_cover_max_pct,
    )
    return items


def group_items_by_date(items: Sequence[Any]) -> dict[str, list[Any]]:
    """Agrupa ítems STAC por fecha ISO ``YYYY-MM-DD``."""
    grouped: dict[str, list[Any]] = {}
    for item in items:
        date_str = item.datetime.strftime("%Y-%m-%d") if item.datetime else ""
        if date_str:
            grouped.setdefault(date_str, []).append(item)
    return dict(sorted(grouped.items()))


def build_s2_catalog(items_or_grouped: Sequence[Any] | dict[str, list[Any]]) -> pd.DataFrame:
    """Construye la tabla inventario ``s2_catalog.csv`` a partir de ítems STAC o diccionario por fecha."""
    if isinstance(items_or_grouped, dict):
        rows = []
        for date_str, date_items in sorted(items_or_grouped.items()):
            first = date_items[0]
            clouds = [it.properties.get("eo:cloud_cover") for it in date_items if it.properties.get("eo:cloud_cover") is not None]
            rows.append(
                {
                    "date": date_str,
                    "n_items": len(date_items),
                    "item_id": first.id,
                    "tile_cloud_pct": float(max(clouds)) if clouds else None,
                    "cloud_cover_pct": float(max(clouds)) if clouds else None,
                    "platform": first.properties.get("platform"),
                    "mgrs_tile": ",".join(sorted({str(it.properties.get("s2:mgrs_tile", "")) for it in date_items})),
                    "processing_baseline": first.properties.get("s2:processing_baseline"),
                }
            )
        return pd.DataFrame(rows)

    rows = [
        {
            "date": item.datetime.strftime("%Y-%m-%d") if item.datetime else "",
            "item_id": item.id,
            "tile_cloud_pct": item.properties.get("eo:cloud_cover"),
            "cloud_cover_pct": item.properties.get("eo:cloud_cover"),
            "platform": item.properties.get("platform"),
            "mgrs_tile": item.properties.get("s2:mgrs_tile"),
            "processing_baseline": item.properties.get("s2:processing_baseline"),
        }
        for item in items_or_grouped
    ]
    return pd.DataFrame(rows)
