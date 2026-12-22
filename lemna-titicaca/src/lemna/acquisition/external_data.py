"""Descarga de variables externas abiertas (ERA5-Land vía Open-Meteo y CHIRPS)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

from lemna.config import DateRangeConfig
from lemna.logging_utils import get_logger

logger = get_logger(__name__)

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def download_era5(
    latitude: float,
    longitude: float,
    date_range: DateRangeConfig,
    output_path: Path,
    timeout_s: int = 30,
) -> Path:
    """Descarga series diarias de temperatura, viento y lluvia ERA5-Land vía Open-Meteo.

    Es idempotente: si ``output_path`` ya existe, no vuelve a consultar la API.

    Parameters
    ----------
    latitude : float
        Latitud representativa de la bahía de Puno en grados decimales.
    longitude : float
        Longitud representativa de la bahía de Puno en grados decimales.
    date_range : DateRangeConfig
        Rango de fechas ISO 8601.
    output_path : Path
        Ruta destino del CSV (p. ej. ``data/external/era5_land/puno_daily.csv``).
    timeout_s : int, optional
        Tiempo máximo de espera HTTP en segundos.

    Returns
    -------
    Path
        Ruta al archivo CSV guardado.
    """
    if output_path.exists() and output_path.stat().st_size > 0:
        logger.info("ERA5-Land ya existe en %s; se omite descarga", output_path)
        return output_path

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": date_range.start_date,
        "end_date": date_range.end_date,
        "daily": "temperature_2m_mean,wind_speed_10m_max,wind_direction_10m_dominant,precipitation_sum",
        "timezone": "America/Lima",
    }
    response = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=timeout_s)
    response.raise_for_status()
    payload = response.json()

    daily_dict = payload.get("daily", {})
    era5_df = pd.DataFrame(daily_dict).rename(columns={"time": "date"})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    era5_df.to_csv(output_path, index=False)
    logger.info("ERA5-Land guardado en %s (%d días)", output_path, len(era5_df))
    return output_path


def download_chirps(
    output_path: Path,
    source_url: str,
    timeout_s: int = 60,
) -> Path:
    """Descarga un archivo de precipitación CHIRPS de forma idempotente.

    Parameters
    ----------
    output_path : Path
        Ruta destino local dentro de ``data/external/chirps/``.
    source_url : str
        URL pública directa del recurso CHIRPS (GeoTIFF o CSV).
    timeout_s : int, optional
        Tiempo máximo de espera HTTP en segundos.

    Returns
    -------
    Path
        Ruta del archivo descargado.
    """
    if output_path.exists() and output_path.stat().st_size > 0:
        logger.info("CHIRPS ya existe en %s; se omite descarga", output_path)
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(source_url, stream=True, timeout=timeout_s) as response:
        response.raise_for_status()
        with output_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=65536):
                if chunk:
                    handle.write(chunk)
    logger.info("CHIRPS descargado en %s", output_path)
    return output_path
