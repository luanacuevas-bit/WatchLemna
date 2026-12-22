"""Descarga idempotente de bandas Sentinel-2 L2A recortadas al AOI."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lemna.config import DownloadConfig
from lemna.constants import TARGET_CRS, TARGET_RESOLUTION_M
from lemna.io.raster import write_cog
from lemna.logging_utils import get_logger

logger = get_logger(__name__)


def download_s2_scene(
    item: Any,
    bbox_wgs84: Sequence[float],
    scene_dir: Path,
    download_cfg: DownloadConfig,
    target_crs: str = TARGET_CRS,
    resolution_m: int = TARGET_RESOLUTION_M,
) -> Path:
    """Descarga y recorta al vuelo las bandas Sentinel-2 L2A de forma idempotente.

    Si una banda ya existe en disco y no está vacía, se omite su descarga.

    Parameters
    ----------
    item : pystac.Item
        Ítem STAC firmado de Sentinel-2 L2A.
    bbox_wgs84 : Sequence of float
        Caja delimitadora ``[min_lon, min_lat, max_lon, max_lat]`` en EPSG:4326.
    scene_dir : Path
        Carpeta destino ``data/raw/s2/<YYYY-MM-DD>/``.
    download_cfg : DownloadConfig
        Lista de bandas y bandera ``include_scl``.
    target_crs : str, optional
        CRS proyectado destino (por defecto ``EPSG:32719``).
    resolution_m : int, optional
        Resolución espacial fija en metros (por defecto 10 m).

    Returns
    -------
    Path
        Carpeta donde quedaron guardadas las bandas recortadas.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject, transform_bounds

    scene_dir.mkdir(parents=True, exist_ok=True)
    west, south, east, north = transform_bounds("EPSG:4326", target_crs, *bbox_wgs84)
    width = int(np.ceil((east - west) / resolution_m))
    height = int(np.ceil((north - south) / resolution_m))
    dst_transform = rasterio.transform.from_origin(west, north, resolution_m, resolution_m)

    requested_bands = list(download_cfg.bands)
    if download_cfg.include_scl and "SCL" not in requested_bands:
        requested_bands.append("SCL")

    for band_name in requested_bands:
        out_path = scene_dir / f"{band_name}.tif"
        if out_path.exists() and out_path.stat().st_size > 0:
            logger.debug("Banda ya descargada, se omite: %s", out_path)
            continue
        if band_name not in item.assets:
            logger.warning("Banda %s ausente en ítem %s", band_name, item.id)
            continue

        is_scl = band_name == "SCL"
        dst_dtype = np.uint8 if is_scl else np.uint16
        resampling = Resampling.nearest if is_scl else Resampling.bilinear
        dst_arr = np.zeros((height, width), dtype=dst_dtype)

        with rasterio.open(item.assets[band_name].href) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=dst_arr,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=target_crs,
                resampling=resampling,
            )

        profile = {
            "crs": target_crs,
            "transform": dst_transform,
            "height": height,
            "width": width,
            "dtype": str(dst_dtype),
            "count": 1,
        }
        write_cog(dst_arr, profile, out_path, band_descriptions=[band_name], nodata=0)

    logger.info("Escena descargada en %s", scene_dir)
    return scene_dir


def _download_band_task(
    band_name: str,
    signed_items: list[Any],
    scene_dir: Path,
    grid: Any,
) -> None:
    """Descarga y mosaica una banda individual con escritura atómica y rango HTTP optimizado."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    out_path = scene_dir / f"{band_name}.tif"
    if out_path.exists() and out_path.stat().st_size > 0:
        return

    is_scl = band_name == "SCL"
    dst_dtype = np.uint8 if is_scl else np.uint16
    resampling = Resampling.nearest if is_scl else Resampling.bilinear
    dst_arr = np.zeros((grid.height, grid.width), dtype=dst_dtype)

    env_opts = {
        "GDAL_HTTP_MULTIRANGE": "YES",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
        "CPL_VSIL_CURL_CHUNK_SIZE": "1048576",
        "GDAL_HTTP_MAX_RETRY": "3",
    }
    with rasterio.Env(**env_opts):
        for it in signed_items:
            if band_name not in it.assets:
                continue
            tile_buf = np.zeros((grid.height, grid.width), dtype=dst_dtype)
            with rasterio.open(it.assets[band_name].href) as src:
                reproject(
                    source=rasterio.band(src, 1),
                    destination=tile_buf,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=grid.transform,
                    dst_crs=grid.crs,
                    resampling=resampling,
                )
            fill_mask = (dst_arr == 0) & (tile_buf > 0)
            dst_arr[fill_mask] = tile_buf[fill_mask]

    profile = {
        "crs": grid.crs,
        "transform": grid.transform,
        "height": grid.height,
        "width": grid.width,
        "dtype": str(dst_dtype),
        "count": 1,
    }
    tmp_path = scene_dir / f".tmp_{band_name}.tif"
    write_cog(dst_arr, profile, tmp_path, band_descriptions=[band_name], nodata=0)
    tmp_path.replace(out_path)


def download_s2_series(
    items_by_date: dict[str, list[Any]],
    raw_s2_dir: Path,
    grid: Any,
    aoi_mask: np.ndarray,
    download_cfg: DownloadConfig,
    *,
    sign_item: Any | None = None,
) -> Any:
    """Descarga y mosaica en paralelo por fecha una serie completa Sentinel-2 sobre ``grid``."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import pandas as pd
    import rasterio

    requested_bands = list(download_cfg.bands)
    if download_cfg.include_scl and "SCL" not in requested_bands:
        requested_bands.append("SCL")

    max_workers = max(1, int(getattr(download_cfg, "max_workers", 8)))
    records: list[dict[str, Any]] = []
    for scene_date, date_items in sorted(items_by_date.items()):
        scene_dir = raw_s2_dir / scene_date
        scene_dir.mkdir(parents=True, exist_ok=True)
        signed_items = [sign_item(it) if sign_item is not None else it for it in date_items]

        pending_bands = [
            b
            for b in requested_bands
            if not ((scene_dir / f"{b}.tif").exists() and (scene_dir / f"{b}.tif").stat().st_size > 0)
        ]
        all_cached = len(pending_bands) == 0
        if pending_bands:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(pending_bands))) as pool:
                futures = [
                    pool.submit(_download_band_task, band_name, signed_items, scene_dir, grid)
                    for band_name in pending_bands
                ]
                for fut in as_completed(futures):
                    fut.result()

        # Calcular % de nubosidad dentro del AOI usando SCL (clases 3, 8, 9, 10)
        aoi_cloud_pct = None
        scl_path = scene_dir / "SCL.tif"
        if scl_path.exists():
            with rasterio.open(scl_path) as scl_src:
                scl_arr = scl_src.read(1)
            in_aoi = aoi_mask == 1
            if np.any(in_aoi):
                cloudy = np.isin(scl_arr[in_aoi], [3, 8, 9, 10])
                aoi_cloud_pct = round(float(100.0 * np.mean(cloudy)), 2)

        records.append({
            "date": scene_date,
            "status": "cached" if all_cached else "downloaded",
            "aoi_cloud_pct": aoi_cloud_pct,
        })

    return pd.DataFrame(records)
