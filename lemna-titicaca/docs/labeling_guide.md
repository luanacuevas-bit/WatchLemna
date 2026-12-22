# Guía de etiquetado en QGIS — Lemna Titicaca

## 1. Visualización recomendada
Abrir `data/interim/<YYYY-MM-DD>/reflectance.tif` en QGIS en composición **falso color vegetación**:
- **Rojo:** `B08` (NIR)
- **Verde:** `B04` (Red)
- **Azul:** `B03` (Green)

Apoyarse en `indices.tif` (bandas `fai` y `ndvi`) y en escenas de meses distintos para diferenciar vegetación fija (*totora*) de vegetación flotante móvil (*Lemna*).

## 2. Esquema de clases obligatorio (`class_id`)

| `class_id` | Nombre (`CLASS_IDS`) | Criterio visual en falso color B08-B04-B03 |
|---|---|---|
| `0` | `water` | Agua abierta limpia o turbia (oscuro/azul-grisáceo, `FAI < 0`, `NDVI < 0`). |
| `1` | `lemna` | Parches flotantes brillantes sobre agua (rojo/magenta claro, bordes fluidos, cambian de posición entre fechas). |
| `2` | `totora` | Vegetación emergente enraizada en franjas litorales/islotes (rojo oscuro/texturado, posición persistente entre meses). |
| `3` | `cloud_shadow` | Nubes blancas brillantes o sombras oscuras proyectadas sobre agua/vegetación. |

## 3. Reglas de archivo y control de versiones
- **CRS de guardado:** `EPSG:4326` (GeoJSON estándar de QGIS).
- **Nombre de archivo:** `data/labels/<YYYY-MM-DD>_labels.geojson`.
- **Atributo obligatorio:** campo entero `class_id` con valores en `{0, 1, 2, 3}`.
- **Cambios solo por Pull Request:** modificar etiquetas invalida comparaciones previas y obliga a regenerar `data/processed/split.json`.
