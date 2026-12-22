"""Lectura y escritura de capas vectoriales (GeoJSON y GeoPackage)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def read_vector(vector_path: Path, target_crs: str | None = None) -> Any:
    """Lee un archivo vectorial y lo reproyecta si se indica ``target_crs``.

    Parameters
    ----------
    vector_path : Path
        Ruta del archivo GeoJSON, GeoPackage o GeoParquet.
    target_crs : str or None, optional
        CRS destino al cual reproyectar la capa.

    Returns
    -------
    geopandas.GeoDataFrame
        Capa vectorial cargada.
    """
    import geopandas as gpd

    if not vector_path.exists():
        raise FileNotFoundError(f"Archivo vectorial no encontrado: {vector_path}")

    if vector_path.suffix.lower() == ".parquet":
        vector_gdf = gpd.read_parquet(vector_path)
    else:
        vector_gdf = gpd.read_file(vector_path)

    if target_crs is not None and vector_gdf.crs is not None and str(vector_gdf.crs) != target_crs:
        vector_gdf = vector_gdf.to_crs(target_crs)
    return vector_gdf


def write_geojson(vector_gdf: Any, output_path: Path) -> Path:
    """Guarda un ``GeoDataFrame`` en formato GeoJSON (EPSG:4326 si tiene CRS).

    Parameters
    ----------
    vector_gdf : geopandas.GeoDataFrame
        Capa vectorial a escribir.
    output_path : Path
        Ruta de salida ``.geojson``.

    Returns
    -------
    Path
        Ruta del archivo generado.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_gdf = vector_gdf.to_crs("EPSG:4326") if vector_gdf.crs is not None else vector_gdf
    export_gdf.to_file(output_path, driver="GeoJSON")
    return output_path


def write_gpkg(vector_gdf: Any, output_path: Path, layer_name: str = "lemna_polygons") -> Path:
    """Guarda un ``GeoDataFrame`` en formato GeoPackage preservando su CRS métrico.

    Parameters
    ----------
    vector_gdf : geopandas.GeoDataFrame
        Capa vectorial a escribir.
    output_path : Path
        Ruta de salida ``.gpkg``.
    layer_name : str, optional
        Nombre de la capa dentro del GeoPackage.

    Returns
    -------
    Path
        Ruta del archivo generado.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    vector_gdf.to_file(output_path, layer=layer_name, driver="GPKG")
    return output_path
