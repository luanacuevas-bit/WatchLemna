"""Lectura validada y escritura de rasters Cloud-Optimized GeoTIFF (COG)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


def read_raster(
    raster_path: Path,
    expected_crs: str | None = None,
    expected_shape: tuple[int, int] | None = None,
    bands: Sequence[int] | None = None,
) -> tuple[np.ndarray, dict[str, Any], tuple[str | None, ...]]:
    """Lee un raster y valida opcionalmente su CRS y dimensiones espaciales.

    Parameters
    ----------
    raster_path : Path
        Ruta del archivo GeoTIFF/COG a leer.
    expected_crs : str or None, optional
        CRS esperado según contrato (p. ej. ``EPSG:32719``).
    expected_shape : tuple of (int, int) or None, optional
        Dimensiones ``(alto, ancho)`` esperadas.
    bands : Sequence of int or None, optional
        Índices 1-based de bandas a leer; ``None`` lee todas las bandas.

    Returns
    -------
    tuple
        Tupla ``(array_chw, profile, band_descriptions)`` con forma ``(C, H, W)``.

    Raises
    ------
    ValueError
        Si el CRS o la forma del raster no coinciden con el contrato esperado.
    """
    import rasterio

    with rasterio.open(raster_path) as src:
        raster_crs = str(src.crs) if src.crs is not None else "None"
        if expected_crs is not None and raster_crs != expected_crs:
            raise ValueError(
                f"CRS esperado {expected_crs}, recibido {raster_crs} en {raster_path}"
            )
        actual_shape = (src.height, src.width)
        if expected_shape is not None and actual_shape != expected_shape:
            raise ValueError(
                f"Forma esperada {expected_shape}, recibida {actual_shape} en {raster_path}"
            )
        array_chw = src.read() if bands is None else src.read(list(bands))
        profile = src.profile.copy()
        descriptions = (
            src.descriptions
            if bands is None
            else tuple(src.descriptions[idx - 1] for idx in bands)
        )
    return array_chw, profile, descriptions


def write_cog(
    array: np.ndarray,
    profile: dict[str, Any],
    output_path: Path,
    band_descriptions: Sequence[str] | None = None,
    nodata: float | int | None = None,
) -> Path:
    """Escribe un array 2D ``(H, W)`` o 3D ``(C, H, W)`` en formato GeoTIFF tiled/comprimido.

    Parameters
    ----------
    array : np.ndarray
        Datos raster 2D o 3D.
    profile : dict
        Perfil espacial de ``rasterio`` (CRS, transform).
    output_path : Path
        Ruta destino del archivo ``.tif``.
    band_descriptions : Sequence of str or None, optional
        Nombre descriptivo asignado a cada banda.
    nodata : float or int or None, optional
        Valor nodata explícito según contrato de capa.

    Returns
    -------
    Path
        Ruta del archivo escrito.
    """
    import rasterio

    array_chw = array[np.newaxis, ...] if array.ndim == 2 else array
    if array_chw.ndim != 3:
        raise ValueError(
            f"Se esperaba array 2D o 3D (C, H, W), recibido shape={array.shape}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_profile = profile.copy()
    out_profile.update(
        driver="GTiff",
        count=array_chw.shape[0],
        height=array_chw.shape[1],
        width=array_chw.shape[2],
        dtype=str(array_chw.dtype),
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
        predictor=2 if np.issubdtype(array_chw.dtype, np.integer) else 3,
    )
    if nodata is not None:
        out_profile["nodata"] = nodata

    with rasterio.open(output_path, "w", **out_profile) as dst:
        dst.write(array_chw)
        if band_descriptions is not None:
            for band_idx, description in enumerate(band_descriptions, start=1):
                if band_idx <= array_chw.shape[0]:
                    dst.set_band_description(band_idx, str(description))
    return output_path
