# Plan de Desarrollo: Detección y Segmentación de Instancias de *Lemna* en la Bahía del Lago Titicaca con Datos Satelitales Open Source

**Versión:** 2.0 (Viable · 100% Open Source · Orientado a Segmentación de Instancias)  
**Duración:** 6 semanas (6 fases con hitos semanales obligatorios)  
**Equipo:** 3 estudiantes (5to semestre, con conocimientos básicos de Python, bases de datos y Git)  
**Infraestructura:** 100% gratuita — Laptops de 8 GB RAM + Google Colab (GPU T4 gratuita) + GitHub Pages  

---

## 1. Resumen Ejecutivo y Objetivos

En **6 semanas**, un equipo de 3 estudiantes construirá un flujo reproducible y 100% abierto para **detectar, segmentar por instancia y cuantificar** parches flotantes de *Lemna* spp. (lenteja de agua) en la **Bahía Interior de Puno** y la **desembocadura del río Coata** (Lago Titicaca), utilizando imágenes satelitales **Sentinel-2 L2A** de los últimos **24 meses**.

A diferencia de una segmentación semántica tradicional (que solo entrega una mancha binaria global), el sistema implementará **segmentación de instancias**, identificando cada parche flotante como un objeto individual (`instance_id`, máscara poligonal, caja delimitadora, confianza, área en hectáreas y densidad espectral), y comparará dos paradigmas técnicos:
1. **Instanciación híbrida (MVP garantizado):** clasificación supervisada por píxel (**Random Forest / XGBoost**) con bandas *Red-Edge* y **persistencia temporal** + separación de parches mediante **Watershed / Componentes Conexos**.
2. **Segmentación de instancias Deep Learning (modelo principal):** **YOLO11-seg / YOLOv8-seg** entrenado en Google Colab sobre composiciones espectrales optimizadas (pseudo-RGB) derivadas de Sentinel-2.

### Objetivo General
Desarrollar, validar y desplegar un modelo reproducible de **detección y segmentación de instancias** de vegetación flotante (*Lemna* spp.) en la Bahía Interior de Puno y la desembocadura del río Coata mediante imágenes Sentinel-2 L2A y datos hidrometeorológicos open source.

### Objetivos Específicos
1. **Automatizar el pipeline de datos satelitales:** consultar y recortar al vuelo escenas Sentinel-2 L2A (24 meses) vía STAC/COGs, corrigiendo el *offset* radiométrico, remuestreando a 10 m y aplicando máscaras actualizadas de bahía y nubes.
2. **Construir un dataset curado de instancias:** etiquetar polígonos individuales por parche (*Lemna*, *totora*, *agua*, *tierra/orilla*) sobre 8–10 escenas representativas (época seca y húmeda) con control de acuerdo inter-anotador.
3. **Implementar y comparar modelos de segmentación de instancias:** línea base por umbrales (`FAI` + `NDVI`), enfoque híbrido (`Random Forest / XGBoost + Watershed`) y enfoque Deep Learning (`YOLO11-seg`), evaluando métricas a nivel píxel (IoU, F1), instancia (`mAP@50`, `mAP@50-95`) y superficie (error en hectáreas).
4. **Analizar la dinámica espacio-temporal (24 meses):** cuantificar la evolución mensual e interanual del área cubierta, el número de parches y su distribución de tamaños, explorando su relación con precipitación (CHIRPS), temperatura y viento previo al pase satelital (ERA5-Land) y nivel del lago (SENAMHI).
5. **Validar y publicar resultados:** validar con protocolo independiente (fotointerpretación ciega cruzada y/o verificación en terreno el mismo día del pase satelital), desplegar un mapa web interactivo en GitHub Pages y elaborar informe científico y póster.

### Preguntas de Investigación
1. ¿Qué combinación de bandas (*Red-Edge*, SWIR), índices espectrales (`FAI`, `NDVI`, `NDAVI`, `MNDWI`) y **persistencia temporal** separa mejor los parches móviles de *Lemna* frente a la *totora* enraizada y el agua turbia?
2. ¿Un modelo de segmentación de instancias *end-to-end* (`YOLO11-seg` sobre composiciones espectrales) supera en precisión de instancia (`mAP@50`) y error de área (ha) a un pipeline híbrido (`Random Forest/XGBoost + Watershed`) y a una línea base de umbrales?
3. ¿Cómo varían la superficie total, el número de parches y la fragmentación de *Lemna* entre meses y años, y qué relación exploratoria guardan con el viento previo al pase satelital, la lluvia y el nivel del lago?

---

## 2. Alcance Real, Unidad Mínima Mapeable (MMU) y Límites Científicos

### Dentro del Alcance (MVP + Modelo Principal)
* **Área de estudio (AOI congelada en Día 1):** Bahía Interior de Puno y zona de la desembocadura del río Coata (archivo `aoi_puno_coata.geojson`).
* **Ventana temporal:** **24 meses completos** de Sentinel-2 L2A (cubre 2 ciclos seco/húmedo, compensando la alta nubosidad de diciembre–marzo sin requerir radar SAR).
* **Unidad Mínima Mapeable (MMU):**
  * **Nivel 1 y 2 (píxel + Watershed):** parches ≥ **4 píxeles** (400 m² = **0.04 ha**).
  * **Nivel 3 (YOLO11-seg en chips 256×256):** parches consolidados ≥ **9 píxeles** (900 m² = **0.09 ha**).
* **Clases del modelo:** 4 clases dentro de la AOI ya libre de nubes: `Lemna` (clase objetivo para instancias), `totora`, `agua` y `tierra_orilla` (evita falsos positivos por playas expuestas tras la bajada del lago).

### Fuera de Alcance y Limitaciones Declaradas
* **Identificación taxonómica de especie:** Sentinel-2 (10 m) detecta *vegetación flotante predominantemente Lemna spp.*, pero sin muestreo de agua simultáneo existe riesgo de confusión en parches dispersos con floraciones densas superficiales de cianobacterias o algas filamentosas. Esta limitación se declara explícitamente en el informe.
* **Sentinel-1 (SAR):** se excluye explícitamente. En banda C ($\lambda \approx 5.6\text{ cm}$), las frondes milimétricas de *Lemna* no generan dispersión volumétrica confiable y el viento sobre el agua domina la señal.
* **Causalidad de eutrofización:** no se infieren cargas de nutrientes ni causas bioquímicas sin datos fisicoquímicos de calidad de agua.
* **Ampliación al Lago Menor y redes pesadas tipo Mask R-CNN / U-Net:** quedan como trabajo futuro.

---

## 3. Ecosistema de Datos 100% Open Source

| Componente | Fuente Open Source | Resolución / Cobertura | Acceso técnico en Python | Nota técnica crítica |
|---|---|---|---|---|
| **Imágenes ópticas** | **Sentinel-2 L2A** vía Microsoft Planetary Computer (`sentinel-2-l2a`) | 10 m (`B2, B3, B4, B8`) y 20 m (`B5, B6, B7, B8A, B11, B12`) · Revisit ~5 días | `pystac-client` + `planetary-computer` + `odc-stac` (COGs recortados al vuelo) | Aplicar corrección de *offset* radiométrico (`-1000` en Baseline ≥ 04.00) y remuestrear bandas de 20 m a 10 m. |
| **Máscara de nubes** | Banda `SCL` + **`OmniCloudMask`** (o `s2cloudless` / `Cloud Score+` vía GEE) | 10 m – 20 m | Paquete Python local o `earthengine-api` | `SCL` de Sen2Cor falla frecuentemente sobre *Lemna* brillante y agua eutrófica a 3,812 m s.n.m.; validar visualmente escenas seleccionadas. |
| **Máscara de bahía** | **Polígono actualizado en QGIS** sobre escena Sentinel-2 reciente (10 m) + refinamiento `MNDWI` | 10 m | `geopandas` + `rasterio` | Reemplaza a JRC Global Surface Water (30 m), que está desactualizado frente al descenso del Lago Titicaca (2023–2025) y omite bordes con totora permanente. |
| **Viento y temperatura** | **ERA5-Land** vía **Open-Meteo Historical API** (o GEE) | ~9–11 km · Horario / Diario | `requests` (JSON/CSV directo, sin NetCDF) | Extraer **velocidad y dirección del viento de las 3–6 h previas al pase satelital** (~10:00 PET) además de promedios diarios. |
| **Precipitación** | **CHIRPS Daily** (Planetary Computer / GEE) | ~5.5 km · Diario | `pystac-client` / `ee` | Agregar acumulado de 7, 15 y 30 días sobre la cuenca Puno–Coata. |
| **Nivel del lago** | **SENAMHI Perú** (Observatorio — estación *Muelle Enafer* / Puno) y boletines ALT | Diario / Mensual | Descarga CSV oficial versionada en `data/external/` | No existe API REST estable; versionar CSV con fecha de descarga y fuente para reproducibilidad. |

---

## 4. Arquitectura Técnica: De la Escena a las Instancias de *Lemna*

```mermaid
flowchart LR
    A["Sentinel-2 L2A (STAC COGs)"] --> B["Preproceso: Clip AOI, Offset BOA, 10m, Nubes"]
    B --> C["Features: Bandas B2-B12 + Índices + Textura + Persistencia 24m"]
    C --> D1["Nivel 1: Umbrales FAI/NDVI + CCL"]
    C --> D2["Nivel 2: RF/XGBoost + Watershed (MVP)"]
    B --> E["Composiciones Pseudo-RGB (Chips 256x256)"]
    E --> D3["Nivel 3: YOLO11-seg (Instancias End-to-End)"]
    D1 --> F["Evaluación Comparativa (IoU, F1, mAP@50, MAE ha)"]
    D2 --> F
    D3 --> F
    F --> G["Polígonos de Instancias + Series 24m + Mapa Web"]
```

### 4.1 Ingeniería de Características Espectrales y Temporales
* **Bandas normalizadas a 10 m:** `B2` (Blue), `B3` (Green), `B4` (Red), `B5, B6, B7, B8A` (Red-Edge), `B8` (NIR), `B11, B12` (SWIR).
* **Índices espectrales:**
  * `NDVI = (B8 - B4) / (B8 + B4)`
  * `NDAVI = (B8 - B2) / (B8 + B2)`
  * `FAI = B8 - [B4 + (B11 - B4) * (λ_NIR - λ_Red) / (λ_SWIR - λ_Red)]`
  * `MNDWI = (B3 - B11) / (B3 + B11)` (separa agua abierta/turbia de tierra)
  * `NDRE = (B8A - B5) / (B8A + B5)` (apoya la separación *Lemna* vs. *totora*)
* **Característica clave anti-totora — Persistencia Temporal (`veg_freq_24m`):** porcentaje de fechas limpias en 24 meses en las que cada píxel presenta `NDVI > 0.20` y `FAI > 0.02`. La *totora* enraizada muestra persistencia alta (>70–80%), mientras que los parches móviles de *Lemna* muestran variabilidad espacial alta.
* **Textura local:** media y desviación estándar en ventana móvil 3×3 sobre `B8` y `FAI`.

### 4.2 Estrategia Progresiva en 3 Niveles (Sin Riesgo de Entrega Vacía)

| Nivel | Enfoque | Entrada | Mecanismo de Instanciación | Hardware | Estado en el Plan |
|---|---|---|---|---|---|
| **Nivel 1 (Baseline)** | Umbrales calibrados (`FAI`, `NDVI`, `MNDWI` + filtro persistencia) | `B3, B4, B8, B11` + `veg_freq_24m` | Morfología + Componentes Conexos (CCL) | Laptop 8 GB | Obligatorio (S3) |
| **Nivel 2 (Híbrido — MVP)** | **Random Forest / XGBoost** por píxel (`scikit-learn` / `xgboost`) | 10 bandas + 5 índices + textura + persistencia | Mapa de probabilidad `P(Lemna)` → apertura/cierre → **Watershed** por picos de `FAI` / distancia | Laptop 8 GB | **Obligatorio (S4–S5)** |
| **Nivel 3 (Deep Learning)** | **YOLO11-seg / YOLOv8-seg** (`ultralytics`) | Chips `256×256` (solape 25%) en **pseudo-RGB espectral** `[FAI_norm, B8, B4]` (y experimento `[B8, B11, B4]`) | **Detección + máscara de instancia nativa** + NMS geográfico al reconstruir mosaico | Google Colab GPU T4 gratis | **Objetivo principal (S5)** |

> **¿Por qué YOLO11-seg con pseudo-RGB en lugar de Mask R-CNN o U-Net?**  
> 1) Permite *transfer learning* inmediato con pesos preentrenados (crucial cuando se tienen 8–10 escenas etiquetadas).  
> 2) Entrena en ~15–25 min en Colab T4 gratuito con `ultralytics` y bajo riesgo de depuración.  
> 3) Produce nativamente cajas, máscaras por instancia y puntajes de confianza (`mAP@50`), resolviendo exactamente el requisito de **detección y segmentación de instancias**.

### 4.3 Protocolo de Etiquetado de Instancias y Control de Fuga (*Data Leakage*)
* **Selección de escenas:** 8 a 10 fechas despejadas (<10% nubes en AOI) cubriendo **época seca (may–oct)** y **época húmeda (nov–abr)** en ambos años.
* **Regla de instanciación en QGIS:** cada parche físicamente separado de *Lemna* se dibuja como un **polígono individual (`Polygon`, nunca `MultiPolygon`)** con atributo `class` (`lemna`, `totora`, `agua`, `tierra_orilla`) y `scene_id`. Para acelerar el trazado sin perder precisión, se puede usar `samgeo` / SAM como asistente de digitalización y corregir manualmente en QGIS.
* **Conversión dual automática (`src/dataset_builder.py`):** a partir del mismo GeoJSON maestro se generan:
  1. Rásteres de etiquetas + tablas de píxeles para **Nivel 2 (RF/XGBoost)**.
  2. Chips `256×256` + archivos `.txt` de polígonos normalizados (formato COCO/YOLO-seg) para **Nivel 3 (YOLO11-seg)**, aplicando *data augmentation* geométrico (rotaciones 90°/180°/270°, volteos H/V).
* **Partición estricta (Train / Val / Test):** separación por **fechas completas y subzonas** (ej. 6 escenas para entrenamiento, 2 para validación, 2 fechas completamente inéditas para prueba final). Nunca mezclar chips o píxeles de la misma fecha entre *train* y *test*.

### 4.4 Postproceso y Atributos por Instancia
Cada instancia detectada (tanto en Nivel 2 como en Nivel 3) se exporta a GeoJSON/GeoPackage con un esquema común:
* `instance_id`, `date`, `model_version`, `confidence_score`
* `area_ha` (en proyección métrica **EPSG:32719 — UTM Zona 19S**), `perimeter_m`, `compactness`
* `fai_mean`, `fai_p90`, `density_class` (`densa` / `dispersa` según umbral de FAI)
* `centroid_lon`, `centroid_lat`, `dist_shore_m`

---

## 5. Validación y Métricas de Evaluación

### 5.1 Métricas Cuantitativas (Comparando Nivel 1 vs. Nivel 2 vs. Nivel 3)
1. **Nivel Instancia (detección + segmentación):** `mAP@50` y `mAP@50-95` (para *Bounding Box* y *Mask*), Precisión/Recall de objetos con emparejamiento IoU ≥ 0.5, y error en conteo de parches.
2. **Nivel Píxel (cobertura semántica):** IoU por clase, F1-score, Precisión, Exhaustividad y Matriz de Confusión (especial atención a confusión `Lemna ↔ totora`).
3. **Nivel Ecológico/Superficie:** Error Absoluto Medio (**MAE en hectáreas**) y error porcentual de área total por escena frente a la referencia.

### 5.2 Protocolo de Referencia Independiente (Realista para *Lemna* móvil)
* **Regla física de sincronía:** si el equipo realiza verificación en campo en Puno (fotos geolocalizadas desde costanera, muelles, Isla Esteves o miradores, o vuelo de dron), la captura **debe realizarse el mismo día del paso de Sentinel-2 (±2–4 horas respecto a ~10:00 PET)**. No usar ventana de ±3 días para validar polígonos de *Lemna* debido al arrastre por viento.
* **Respaldo 100% open source (obligatorio aunque haya campo):** protocolo de **fotointerpretación ciega cruzada** entre integrantes (un integrante evalúa 2 fechas que no etiquetó, usando composiciones falso color `B8-B4-B3`, `B8-B11-B4` y la capa de persistencia 24 meses para distinguir totora fija de *Lemna*). Se reporta el **índice Kappa de Cohen** (objetivo ≥ 0.80) en una submuestra de calibración en Semana 4.

---

## 6. Equipo y Roles (3 Integrantes con Respaldo Cruzado)

| Rol | Lidera | Apoya en | Stack principal |
|---|---|---|---|
| **1. Ingeniería de Datos y Geoproceso** (coordina Git) | Repositorio, AOI, descarga STAC Planetary Computer, corrección *offset*, nubes, índices, capa de persistencia 24 m y Nivel 1 (umbrales). | Exportación de chips para YOLO-seg. | `pystac-client`, `odc-stac`, `rasterio`, `xarray`, Git |
| **2. Modelado y Segmentación de Instancias** | Pipeline GeoJSON → tablas/chips YOLO-seg, Nivel 2 (`RF/XGBoost + Watershed`), Nivel 3 (`YOLO11-seg` en Colab), postproceso y métricas (`mAP`, `IoU`, `F1`). | Auditoría de etiquetas en QGIS. | `scikit-learn`, `xgboost`, `scikit-image`, `ultralytics`, Colab |
| **3. Validación, Clima y Visualización** | Protocolo de validación ciega/campo, extracción climática (Open-Meteo, CHIRPS, SENAMHI), serie temporal 24 m, mapa web en GitHub Pages, informe y póster. | Análisis de errores por subzona y redacción técnica. | `geopandas`, `pandas`, `matplotlib`, `folium`/`leaflet` |

*Nota operativa:* En **Semana 3–4**, los **3 integrantes etiquetan en paralelo** (3 escenas cada uno + revisión cruzada) para garantizar velocidad y calidad del dataset.

---

## 7. Cronograma de 6 Semanas e Hitos Obligatorios

```mermaid
flowchart TD
    S1["S1: Entorno, AOI y Nivelación"] --> S2["S2: Pipeline Sentinel-2 24m + Nubes + Persistencia"]
    S2 --> S3["S3: Baseline Umbrales + Inicio Etiquetado Instancias"]
    S3 --> S4["S4: Dataset Auditado (Kappa>=0.8) + Nivel 2 (RF+Watershed)"]
    S4 --> S5["S5: Nivel 3 (YOLO11-seg) + Inferencia Serie 24m + Validación"]
    S5 --> S6["S6: Análisis Climático + Mapa Web + Informe y Póster"]
```

| Semana | Actividades clave | Hito de control (Entregable verificable) | Criterio de aceptación |
|---|---|---|---|
| **S1** | Nivelación guiada (STAC, índices, QGIS, métricas). Definición de AOI (`aoi_puno_coata.geojson`), máscara de bahía a 10 m y estructura Git. | **Entorno y AOI congelados** | Repo con `environment.yml`, AOI validada y notebook que descarga y visualiza 1 escena con *offset* corregido. |
| **S2** | Descarga de 24 meses de recortes Sentinel-2 L2A (<20% nubes), máscara de nubes, cálculo de índices (`NDVI`, `FAI`, `NDAVI`, `MNDWI`, `NDRE`) y capa de persistencia 24 m. | **Catálogo preprocesado (24 meses)** | Inventario de fechas limpias (≥50 escenas útiles), cubo preprocesado reproducible y mapa de persistencia para separar totora. |
| **S3** | Implementación de **Nivel 1** (umbrales + CCL). Definición de guía de etiquetado de instancias e inicio de digitalización en QGIS (3 escenas piloto). | **Baseline de umbrales + Guía de etiquetado** | Primer mapa de instancias por umbral con área en ha y primeras 3 escenas etiquetadas revisadas. |
| **S4** | **Etiquetado colaborativo completo (8–10 escenas)**, cálculo de acuerdo inter-anotador (**Kappa**), conversión a chips YOLO-seg y entrenamiento de **Nivel 2 (RF/XGBoost + Watershed)**. | **Dataset auditado + MVP Híbrido listo** | GeoJSON maestro (≥8 escenas, Kappa ≥ 0.80), split por fechas congelado y Nivel 2 evaluado con IoU/F1/MAE ha. |
| **S5** | Entrenamiento y ajuste de **Nivel 3 (`YOLO11-seg` en Colab T4)**, comparación cuantitativa N1 vs. N2 vs. N3, validación ciega/campo e inferencia sobre toda la serie de 24 meses con el mejor modelo. | **Modelo de instancias validado + Serie 24 m** | Tabla comparativa (`mAP@50`, `IoU`, `F1`, error en ha), matriz de confusión y serie temporal de instancias y hectáreas. |
| **S6** | Cruce exploratorio con Open-Meteo (viento previo al pase, T°), CHIRPS (lluvia) y SENAMHI (nivel lago). Mapa web en GitHub Pages (GeoJSON simplificado), artículo y póster. | **Entrega final reproducible** | Pipeline ejecutable de inicio a fin, mapa web en vivo, informe formato artículo (con limitaciones declaradas) y póster. |

---

## 8. Estructura del Repositorio Reproducible

```text
lemna-titicaca-instances/
├── configs/
│   └── params.yaml                # Fechas, AOI, umbrales, bandas, hiperparámetros
├── data/
│   ├── aoi/                       # aoi_puno_coata.geojson, bahia_mask_10m.geojson
│   ├── external/                  # senamhi_nivel_lago.csv (versionado con fuente)
│   ├── labels/                    # instancias_maestro.geojson (sí se sube a Git)
│   └── raw/                       # COGs/chips locales (en .gitignore)
├── notebooks/
│   ├── 01_descarga_stac_24m.ipynb
│   ├── 02_indices_y_persistencia.ipynb
│   ├── 03_baseline_y_rf_watershed.ipynb
│   ├── 04_entrenamiento_yolo11_seg_colab.ipynb
│   └── 05_validacion_series_y_clima.ipynb
├── src/
│   ├── stac_loader.py             # Descarga COGs, offset BOA, remuestreo 10 m
│   ├── indices.py                 # NDVI, FAI, NDAVI, MNDWI, NDRE, persistencia
│   ├── dataset_builder.py         # GeoJSON -> tablas píxel y chips YOLO-seg
│   ├── instance_postprocess.py    # Watershed, NMS geográfico, vectorización, ha
│   └── metrics.py                 # IoU, F1, mAP@50, MAE ha, Kappa
├── web/                           # Leaflet / Folium para GitHub Pages (<5 MB)
├── results/                       # Figuras, tablas, métricas, GeoJSON resumidos
├── environment.yml
└── README.md
```

---

## 9. Riesgos Reales y Mitigaciones Efectivas

| Riesgo | Probabilidad | Mitigación técnica concreta |
|---|---|---|
| **Alta nubosidad en época de lluvias (dic–mar)** | Alta | Usar ventana de **24 meses** (no 12) para capturar suficientes escenas despejadas en ambos ciclos estacionales; reportar huecos temporales explícitamente en la serie. |
| **Confusión *Lemna* vs. *totora*** | Alta | Combinar bandas **Red-Edge/SWIR** con la capa de **persistencia temporal de 24 meses** (totora = fija; *Lemna* = móvil) y entrenar con clase `totora` bien representada. |
| **Confusión *Lemna* dispersa vs. cianobacterias** | Media | Separar en atributos `densa` vs. `dispersa` por cuartiles de FAI y declarar en el informe la limitación espectral sin muestreo de agua in situ. |
| **Falsos positivos en orillas secas (bajada del lago)** | Alta | Reemplazar JRC por polígono de bahía actualizado a 10 m + clase `tierra_orilla` explícita. |
| **Pocos datos para Deep Learning (`YOLO11-seg`)** | Media-Alta | Usar composiciones pseudo-RGB con *transfer learning*, chips `256×256` con solape y aumento geométrico; mantener **Nivel 2 (RF/XGBoost + Watershed)** como MVP garantizado desde Semana 4. |
| **Desplazamiento de *Lemna* por viento al validar** | Alta | Exigir sincronía el **mismo día (±2–4 h)** si se toman fotos en campo; respaldar siempre con fotointerpretación ciega cruzada y Kappa ≥ 0.80. |
| **Límites de Colab o RAM local (8 GB)** | Media | Trabajar siempre recortado a la AOI en COGs; guardar pesos intermedios en Google Drive durante entrenamiento en Colab. |

---

## 10. Rúbrica de Evaluación Sugerida (100%)

| Criterio | Peso | Evidencia objetiva |
|---|---|---|
| **Reproducibilidad e ingeniería de datos** | 20% | Repositorio funcional con `environment.yml`, STAC automatizado, corrección de *offset* y máscara actualizada. |
| **Calidad de detección y segmentación de instancias** | 25% | Comparativa rigurosa Nivel 1 vs. Nivel 2 vs. Nivel 3 (`mAP@50`, `IoU`, `F1`, sin fuga de datos). |
| **Validación y cuantificación de superficie** | 15% | Matriz de confusión, Kappa inter-anotador (≥0.80) y MAE de área en hectáreas sobre fechas inéditas. |
| **Análisis espacio-temporal y variables climáticas** | 15% | Serie de 24 meses (área, número y tamaño de parches) cruzada con viento previo, lluvia y nivel del lago. |
| **Trabajo en equipo y control de versiones** | 10% | Commits balanceados, ramas/PRs, issues cerrados por hito S1–S6. |
| **Mapa web, informe científico y póster** | 15% | Mapa interactivo desplegado en GitHub Pages + artículo claro con limitaciones metodológicas bien discutidas. |
