"""Construcción de grilla métrica fija y máscara del AOI para descarga Sentinel-2."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class AoiGrid:
    """Grilla ráster fija en coordenadas proyectadas."""

    crs: str
    resolution_m: int
    transform: Any
    width: int
    height: int
    bounds_proj: tuple[float, float, float, float]

    def estimate_scene_size_mb(self, n_bands: int, bytes_per_pixel: int = 2) -> float:
        """Estima el tamaño sin comprimir (MB) de una escena multibanda."""
        return float((self.width * self.height * n_bands * bytes_per_pixel) / (1024**2))


def build_aoi_grid(
    bbox_wgs84: Sequence[float],
    target_crs: str,
    resolution_m: int = 10,
) -> AoiGrid:
    """Genera una grilla alineada a múltiplos de ``resolution_m`` sobre el AOI."""
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds

    west, south, east, north = transform_bounds("EPSG:4326", target_crs, *bbox_wgs84)
    west = float(np.floor(west / resolution_m) * resolution_m)
    south = float(np.floor(south / resolution_m) * resolution_m)
    east = float(np.ceil(east / resolution_m) * resolution_m)
    north = float(np.ceil(north / resolution_m) * resolution_m)

    width = int(round((east - west) / resolution_m))
    height = int(round((north - south) / resolution_m))
    transform = from_origin(west, north, resolution_m, resolution_m)

    return AoiGrid(
        crs=target_crs,
        resolution_m=resolution_m,
        transform=transform,
        width=width,
        height=height,
        bounds_proj=(west, south, east, north),
    )


def build_aoi_mask(aoi_gdf: Any, grid: AoiGrid) -> np.ndarray:
    """Rasteriza el polígono del AOI a una máscara binaria ``uint8`` ``(H, W)``."""
    from rasterio.features import rasterize

    proj_gdf = aoi_gdf.to_crs(grid.crs)
    shapes = [(geom, 1) for geom in proj_gdf.geometry if geom is not None and not geom.is_empty]
    return rasterize(
        shapes=shapes,
        out_shape=(grid.height, grid.width),
        transform=grid.transform,
        fill=0,
        dtype=np.uint8,
        all_touched=True,
    )
