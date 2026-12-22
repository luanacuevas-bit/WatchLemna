"""Vectorización de máscaras a polígonos y cálculo de atributos por parche."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage

from lemna.constants import SQUARE_METERS_PER_HECTARE, TARGET_CRS, TARGET_RESOLUTION_M


def mask_to_polygons(
    binary_mask: np.ndarray,
    transform: Any,
    crs: str = TARGET_CRS,
    connectivity: int = 8,
) -> Any:
    """Convierte una máscara binaria 2D en un ``GeoDataFrame`` de polígonos individuales.

    Parameters
    ----------
    binary_mask : np.ndarray
        Máscara binaria 2D ``(H, W)`` en ``{0, 1}``.
    transform : affine.Affine
        Transformación geoespacial de la grilla.
    crs : str, optional
        CRS métrico del raster (por defecto ``EPSG:32719``).
    connectivity : int, optional
        Vecindad para componentes conexos (4 u 8).

    Returns
    -------
    geopandas.GeoDataFrame
        Polígonos con columna ``object_id`` y geometría en ``crs``.
    """
    import geopandas as gpd
    from rasterio.features import shapes
    from shapely.geometry import shape

    structure = ndimage.generate_binary_structure(2, 2 if connectivity == 8 else 1)
    labeled_arr, n_objects = ndimage.label(binary_mask.astype(bool), structure=structure)
    if n_objects == 0:
        return gpd.GeoDataFrame(columns=["object_id", "geometry"], geometry="geometry", crs=crs)

    records = [
        {"object_id": int(obj_id), "geometry": shape(geom_dict)}
        for geom_dict, obj_id in shapes(
            labeled_arr.astype(np.int32),
            mask=labeled_arr > 0,
            transform=transform,
        )
    ]
    return gpd.GeoDataFrame(records, geometry="geometry", crs=crs)


def add_polygon_attributes(
    polygons_gdf: Any,
    scene_date: str,
    fai_arr: np.ndarray | None = None,
    water_mask: np.ndarray | None = None,
    transform: Any | None = None,
    fai_dense_min: float = 0.08,
    resolution_m: float = TARGET_RESOLUTION_M,
) -> Any:
    """Agrega fecha, ``area_ha``, compacidad, centroide, distancia a orilla y densidad FAI.

    Parameters
    ----------
    polygons_gdf : geopandas.GeoDataFrame
        Polígonos en CRS métrico generados por ``mask_to_polygons``.
    scene_date : str
        Fecha ISO 8601 de la escena (``YYYY-MM-DD``).
    fai_arr : np.ndarray or None, optional
        Arreglo FAI ``(H, W)`` alineado para estimar densidad espectral.
    water_mask : np.ndarray or None, optional
        Máscara de agua ``(H, W)`` para estimar distancia a la orilla en metros.
    transform : affine.Affine or None, optional
        Transformación espacial necesaria cuando se suministran ``fai_arr`` o ``water_mask``.
    fai_dense_min : float, optional
        Corte de FAI medio para clasificar un parche como ``dense`` vs ``sparse``.
    resolution_m : float, optional
        Tamaño de píxel en metros.

    Returns
    -------
    geopandas.GeoDataFrame
        Copia enriquecida con todos los atributos de dominio.
    """
    enriched_gdf = polygons_gdf.copy()
    if enriched_gdf.empty:
        for col in (
            "date",
            "area_ha",
            "perimeter_m",
            "compactness",
            "centroid_x_m",
            "centroid_y_m",
            "shore_distance_m",
            "fai_mean",
            "density_class",
        ):
            enriched_gdf[col] = []
        return enriched_gdf

    area_m2 = enriched_gdf.geometry.area.astype(float)
    perimeter_m = enriched_gdf.geometry.length.astype(float)
    compactness = np.where(
        perimeter_m > 0,
        (4.0 * math.pi * area_m2) / (perimeter_m**2),
        0.0,
    )
    centroids = enriched_gdf.geometry.centroid

    enriched_gdf["date"] = scene_date
    enriched_gdf["area_ha"] = np.round(area_m2 / SQUARE_METERS_PER_HECTARE, 6)
    enriched_gdf["perimeter_m"] = np.round(perimeter_m, 2)
    enriched_gdf["compactness"] = np.round(compactness, 4)
    enriched_gdf["centroid_x_m"] = np.round(centroids.x.astype(float), 2)
    enriched_gdf["centroid_y_m"] = np.round(centroids.y.astype(float), 2)

    fai_means: list[float] = []
    shore_distances_m: list[float] = []
    dist_map_m = (
        ndimage.distance_transform_edt(water_mask.astype(bool)) * resolution_m
        if water_mask is not None
        else None
    )

    if transform is not None and (fai_arr is not None or dist_map_m is not None):
        from rasterio.features import rasterize

        ref_shape = fai_arr.shape if fai_arr is not None else dist_map_m.shape
        for geom in enriched_gdf.geometry:
            poly_mask = rasterize(
                [(geom, 1)],
                out_shape=ref_shape,
                transform=transform,
                fill=0,
                dtype=np.uint8,
            ).astype(bool)
            if fai_arr is not None and np.any(poly_mask):
                fai_means.append(float(np.nanmean(fai_arr[poly_mask])))
            else:
                fai_means.append(float("nan"))

            if dist_map_m is not None and np.any(poly_mask):
                shore_distances_m.append(float(np.nanmean(dist_map_m[poly_mask])))
            else:
                shore_distances_m.append(float("nan"))
    else:
        fai_means = [float("nan")] * len(enriched_gdf)
        shore_distances_m = [float("nan")] * len(enriched_gdf)

    enriched_gdf["fai_mean"] = np.round(fai_means, 5)
    enriched_gdf["shore_distance_m"] = np.round(shore_distances_m, 2)
    enriched_gdf["density_class"] = [
        "dense" if (np.isfinite(val) and val >= fai_dense_min) else "sparse"
        for val in fai_means
    ]
    return enriched_gdf
