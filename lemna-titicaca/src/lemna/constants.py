"""Constantes del dominio: bandas Sentinel-2, clases de etiqueta y CRS."""

from __future__ import annotations

TARGET_CRS = "EPSG:32719"  # UTM 19S, cubre la bahía de Puno y río Coata
TARGET_RESOLUTION_M = 10

S2_BANDS: tuple[str, ...] = (
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B11",
    "B12",
)

S2_WAVELENGTHS_NM: dict[str, float] = {
    "B04": 665.0,
    "B08": 842.0,
    "B11": 1610.0,
}

# Clases SCL inválidas de Sen2Cor: sombra de nube, nube media, nube alta, cirro
SCL_INVALID_CLASSES: tuple[int, ...] = (3, 8, 9, 10)

CLASS_IDS: dict[str, int] = {
    "water": 0,
    "lemna": 1,
    "totora": 2,
    "cloud_shadow": 3,
}
ID_TO_CLASS_NAME: dict[int, str] = {
    class_id: name for name, class_id in CLASS_IDS.items()
}
IGNORE_CLASS_ID = 255
MASK_NODATA_VALUE = 255

# Fecha de entrada en vigencia del offset radiométrico +1000 en Sentinel-2 L2A (Baseline 04.00)
S2_BASELINE_0400_DATE = "2022-01-25"
S2_BASELINE_0400_OFFSET = -1000.0
S2_REFLECTANCE_SCALE = 10000.0

SQUARE_METERS_PER_HECTARE = 10000.0
