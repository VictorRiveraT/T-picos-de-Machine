# PinSearch: Buscador Multimodal de Imágenes con CLIP, CIR y PostgreSQL + pgvector

Proyecto Final desarrollado para **Tópicos Avanzados en Machine Learning** (UPCH, 2026-II).

> **Integrantes:** Jesús Morales Alvarado, Vanesa Rioja Cruz y Victor Rivera Torres

---

## Resumen Ejecutivo

**PinSearch** es un sistema web completo de recuperación multimodal de imágenes construido sobre **20 000 fotografías reales de MS-COCO 2017** (`5 000 val2017` + `15 000 train2017`). Permite buscar por **texto en español o inglés**, por **imagen cargada**, por **similitud visual instantánea** a partir de cualquier pin del catálogo y mediante **búsqueda compuesta imagen + texto (CIR, *Composed Image Retrieval*)**.

Toda la persistencia y búsqueda vectorial se ejecuta exclusivamente en **PostgreSQL + pgvector** con índice aproximado **HNSW** (`m = 32`, `ef_construction = 100`, `ef_search = 100`) y comparación contra búsqueda exacta (`modo=flat`) sobre la misma tabla, completamente contenerizado con **Docker Compose**.

| Componente | Especificación |
| --- | --- |
| **Dataset** | **20 000 imágenes reales** de MS-COCO 2017 (`5 000 val2017` + `15 000 train2017`, `80` categorías y `~100 000` captions) |
| **Codificador multimodal (base `main`)** | `openai/clip-vit-base-patch32` (Hugging Face `transformers`, embeddings L2-normalizados de **512 dimensiones**) |
| **Traductor local (`es → en`)** | `Helsinki-NLP/opus-mt-es-en` (MarianMT local con detección híbrida vocabulario + `langdetect` y caché LRU) |
| **Base de datos y motor vectorial** | PostgreSQL 17 + **pgvector 0.8.7** (`VECTOR(512)`, índice **HNSW** coseno y atributos `JSONB + GIN`) |
| **Backend & Frontend** | FastAPI + Uvicorn (`app/main.py`) e interfaz web responsive sin dependencias externas (`static/index.html`) |
| **Modos de búsqueda** | `Texto → Imagen`, `Imagen → Imagen`, `Similares` (vector persistido) y `Compuesta (CIR)` |
| **Ramas comparativas** | `v6-vit-b16-laion2b` (`OpenCLIP ViT-B/16 LAION-2B`, 512d) y `v6-rn50-openai` (`CLIP RN50 OpenAI`, 1024d) |
| **Presentación final** | [docs/Presentación (PinSearch).pdf](docs/Presentaci%C3%B3n%20(PinSearch).pdf) |

---

## Arquitectura del Sistema

```text
                      ┌─────────────────── Docker Compose ───────────────────┐
                      │                                                      │
                      │                ┌──────────────┐                      │
                      │           ┌───►│   MarianMT   │                      │
                      │           │    │  (es → en)   │                      │
                      │           │    └──────┬───────┘                      │
┌───────────┐   HTTP  │  ┌────────┴─┐         ▼            ┌──────────────┐  │
│ Navegador │◄───────►├─►│ FastAPI  ├────►┌───────────┐───►│  PostgreSQL  │  │
│ HTML + JS │         │  │app/main  │     │ CLIP 512d │    │   pgvector   │  │
└───────────┘         │  └────┬─────┘     │  (L2 = 1) │    │ HNSW + GIN   │  │
                      │       │           └───────────┘    └──────▲───────┘  │
                      │       │ (consulta/guarda)                 │          │
                      │       ▼                                   │          │
                      │  ┌───────────┐        cache hit           │          │
                      │  │ Caché LRU │ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─┘          │
                      │  └───────────┘                                       │
                      └──────────────────────────────────────────────────────┘
```

### Flujos de Búsqueda
1. **Texto → Imagen:** consulta en español o inglés → detección de idioma + traducción local MarianMT (con caché LRU de `4 096` entradas) → vectorización CLIP (con caché LRU de `2 048` embeddings) → búsqueda coseno `embedding <=> consulta` en pgvector → top-$k$.
2. **Imagen → Imagen:** imagen subida → conversión RGB → `embed_imagenes` (CLIP) → normalización L2 → búsqueda coseno en pgvector → top-$k$.
3. **Búsqueda visual instantánea (`Similares`):** recupera directamente el vector ya almacenado en PostgreSQL para ese pin (sin volver a ejecutar CLIP) y devuelve los vecinos más cercanos excluyendo la propia imagen.
4. **Búsqueda Compuesta (CIR):** fusiona el vector visual $v_{\text{img}}$ y el vector del modificador textual $v_{\text{text}}$ en el espacio latente compartido de CLIP:

$$v_{\text{comp}} = \frac{\alpha \, v_{\text{img}} + (1 - \alpha) \, v_{\text{text}}}{\|\alpha \, v_{\text{img}} + (1 - \alpha) \, v_{\text{text}}\|_2}, \qquad \alpha \in [0{,}05,\; 0{,}95]$$

---

## Esquema de Base de Datos y Estrategia Vectorial

Definido en [`app/catalogo.py`](app/catalogo.py):

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE images (
    id         BIGSERIAL PRIMARY KEY,
    filename   TEXT NOT NULL UNIQUE,
    split      TEXT NOT NULL,
    caption    TEXT NOT NULL DEFAULT '',
    attributes JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding  VECTOR(512) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX images_attributes_gin ON images USING gin (attributes);
CREATE INDEX images_embedding_hnsw ON images
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 32, ef_construction = 100);
```

- **Espacio en disco (20 000 registros):** ~`57 MB` la tabla + ~`55 MB` el índice HNSW (~`112 MB` total, ~`2,9 KB` de vector/metadatos por imagen).
- **Mismo SQL para `hnsw` y `flat`:** ambos ordenan por `embedding <=> :q` y calculan `score = 1 - distancia`; `modo=hnsw` fija `enable_seqscan = off` y `hnsw.ef_search = 100` (con `hnsw.iterative_scan = strict_order` cuando se filtra por `familia`), mientras `modo=flat` fuerza barrido exacto (`enable_indexscan = off`).
- **Atributos derivados (`JSONB`):** [`app/atributos.py`](app/atributos.py) agrupa las 80 categorías COCO y captions en `objetos`, `familias` (`personas`, `vehiculos`, `animales`, `comida`, `muebles`, `electronica`), `colores`, `acciones` y `escenas` (derivados por reglas, no etiquetas humanas independientes).

---

## Estructura del Proyecto

```text
Final/
├── app/                              # Núcleo de la aplicación
│   ├── __init__.py
│   ├── main.py                       # API FastAPI y servidor de archivos estáticos
│   ├── catalogo.py                   # Pool psycopg, esquema SQL, índice HNSW y consultas
│   ├── embeddings.py                 # Inferencia CLIP ViT-B/32 y traductor MarianMT (es → en)
│   └── atributos.py                  # Extracción y agrupación de atributos semánticos COCO
├── scripts/                          # Pipeline de datos, evaluación y diagnóstico
│   ├── __init__.py
│   ├── descargar_dataset.py          # Descarga COCO val2017 (5 000 imágenes) y anotaciones
│   ├── ampliar_dataset.py            # Ampliación reproducible con COCO train2017 hasta 20 000
│   ├── preparar_metadata.py          # Genera data/coco_metadata.json con captions y atributos
│   ├── indexar.py                    # Indexación incremental CLIP → PostgreSQL + índice HNSW
│   ├── benchmark.py                  # Escalabilidad HNSW vs búsqueda exacta (1k–20k)
│   ├── evaluar.py                    # Evaluación texto → imagen (Recall@K, MRR@10)
│   ├── evaluar_imagenes.py           # Evaluación imagen → imagen (ObjectHit@K)
│   ├── carga.py                      # Prueba de carga HTTP concurrente
│   ├── verificar_despliegue.py       # Verificación integral end-to-end de todos los endpoints
│   └── ver_procesamiento_vectores.py # Inspector CLI paso a paso del pipeline vectorial
├── static/
│   └── index.html                    # Interfaz web responsive (escritorio, tablet y móvil)
├── reportes/                         # Reportes vigentes (20k) y carpeta historico/ (5k/10k)
│   ├── README.md
│   ├── escalabilidad_pgvector.png
│   ├── resultados_escalabilidad_pgvector.json
│   ├── resultados_evaluacion_pgvector.json
│   ├── resultados_evaluacion_imagenes.json
│   ├── resultados_carga.json
│   └── historico/
├── docs/
│   └── Presentación (PinSearch).pdf  # Presentación final del proyecto
├── anotaciones/                      # Captions de referencia COCO val2017
├── Dockerfile                        # Contenedor de la API PinSearch
├── docker-compose.yml                # Orquestación de PostgreSQL + pgvector y PinSearch
├── vercel.json                       # Reglas de proxy/despliegue del frontend
├── requirements.txt                  # Dependencias de Python (sin FAISS)
└── README.md
```

*(Las carpetas pesadas `.venv/`, `data/`, `descargas/` e `imagenes/` se mantienen localmente fuera de Git.)*

---

## Endpoints de la API

| Método y Ruta | Parámetros Principales | Descripción |
| --- | --- | --- |
| `GET /` | — | Sirve la interfaz web responsive (`static/index.html`, `Cache-Control: no-cache`) |
| `GET /api/info` | — | Total de imágenes indexadas, modelo activo, dimensión y motores disponibles |
| `GET /api/buscar/texto` | `q`, `k` (1–48), `modo` (`hnsw`\|`flat`), `traducir`, `umbral` (0–1), `familia` | Búsqueda multimodal texto → imagen con traducción automática y filtro JSONB opcional |
| `POST /api/buscar/imagen` | `archivo` (multipart), `k`, `modo`, `umbral` | Búsqueda por similitud visual subiendo una imagen local |
| `GET /api/buscar/similar` | `id` (ej. `000000067106.jpg`), `k`, `modo`, `umbral` | Vecinos más cercanos reutilizando el embedding persistido en PostgreSQL |
| `POST /api/buscar/compuesta` | `id_imagen` o `archivo`, `texto_modificador`, `peso_imagen` ($\alpha$), `k`, `modo`, `umbral` | Búsqueda Compuesta Multimodal (CIR) |

---

## Resultados Cuantitativos Medidos

Todos los reportes JSON y gráficos se encuentran documentados en [`reportes/README.md`](reportes/README.md).

### 1. Escalabilidad Vectorial (`HNSW` vs. Búsqueda Exacta)
Medido con [`scripts/benchmark.py`](scripts/benchmark.py) sobre subconjuntos temporales de embeddings COCO reales (100 consultas por tamaño, `k = 10`, planes verificados con `EXPLAIN`):

| Imágenes | HNSW p50 (ms) | HNSW p95 (ms) | Exacta p50 (ms) | Exacta p95 (ms) | Aceleración p50 | Recall@10 vs. Exacta | Construcción HNSW |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 000 | 4,43 | 4,87 | 3,93 | 4,52 | 0,9× | 100 % | 0,40 s |
| 5 000 | 5,13 | 6,43 | 14,38 | 15,22 | 2,8× | 100 % | 2,43 s |
| 10 000 | 5,87 | 7,76 | 26,28 | 28,10 | 4,5× | 100 % | 5,70 s |
| **20 000** | **6,26** | **8,66** | **47,65** | **51,36** | **7,6×** | **100 %** | **13,04 s** |

### 2. Calidad de Recuperación y Carga HTTP (`main`, 20 000 imágenes)
- **Texto → Imagen** (`1 000` captions COCO): **Recall@1 `17,9 %`** · **Recall@5 `34,5 %`** · **Recall@10 `45,1 %`** · **MRR@10 `0,2552`**.
- **Imagen → Imagen** (`500` consultas, categoría COCO como proxy semántico): **ObjectHit@10 `90,4 %`**.
- **Carga HTTP concurrente** (`400/400` solicitudes exitosas en CPU local incluyendo CLIP):

| Concurrencia | Solicitudes OK | p50 (ms) | p95 (ms) | Throughput (req/s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 100/100 | 31,88 | 55,28 | 27,02 |
| 4 | 100/100 | 101,28 | 115,98 | **38,92** |
| 8 | 100/100 | 250,29 | 272,53 | 32,00 |
| 16 | 100/100 | 529,57 | 580,28 | 30,06 |

### 3. Comparativa Controlada de 3 Modelos CLIP (`20 000` imágenes, GPU GTX 1650)
Evaluados con el mismo evaluador (`scripts/comparar_modelos.py`) y muestras idénticas (`500` captions, `100` imágenes, `79` categorías COCO) en las ramas dedicadas:

| Métrica | `main` (`ViT-B/32`, 512d) | `v6-vit-b16-laion2b` (`ViT-B/16`, 512d) | `v6-rn50-openai` (`RN50`, 1024d) |
| --- | ---: | ---: | ---: |
| **Caption Recall@10** | 41,8 % | **55,0 %** | 39,6 % |
| **Objetos mAP@10** | 0,8203 | **0,8877** | 0,7985 |
| **Imagen → Imagen ObjectHit@10** | 91,0 % | **97,0 %** | 93,0 % |
| **Inferencia Texto p50 (ms)** | 12,54 | **6,38** | 7,68 |
| **Inferencia Imagen p50 (ms)** | 14,90 | 32,01 | **13,52** |
| **Imágenes/s (lote 16)** | 61,74 | 32,56 | **70,49** |
| **Búsqueda HNSW p50 (ms)** | 6,11 | **6,09** | 9,61 |
| **Índice HNSW (MiB)** | **52,09** | **52,09** | 156,26 |

- **`ViT-B/16 (LAION-2B)`** lidera en calidad (`+13,2 pts` en Recall@10) manteniendo la misma latencia de búsqueda HNSW (`6,09 ms`), a costa de vectorizar imágenes `2,1×` más lento.
- **`RN50 (OpenAI)`** logra el mayor throughput de imágenes (`70,49 img/s`), pero sus vectores de `1024` dimensiones triplican el tamaño del índice HNSW (`156,26 MiB`).
- **`ViT-B/32`** ofrece el mejor equilibrio general para despliegue ligero en CPU/Docker y es el modelo base de `main`.

---

## Instalación y Ejecución desde un Clon

Desde la carpeta `Final/` (con Python 3.11 o 3.12 y Docker):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
docker compose up -d db
.\.venv\Scripts\python.exe scripts/descargar_dataset.py
.\.venv\Scripts\python.exe scripts/ampliar_dataset.py --target 20000
.\.venv\Scripts\python.exe scripts/preparar_metadata.py
.\.venv\Scripts\python.exe scripts/indexar.py
docker compose up -d --build pinsearch
.\.venv\Scripts\python.exe scripts/verificar_despliegue.py --expected-count 20000
```

Abre [http://localhost:8000](http://localhost:8000). Todas las descargas e indexaciones son **incrementales y reanudables** sin recalcular embeddings ya guardados en PostgreSQL.

### Ejecución local sin reconstruir el contenedor de la API

```powershell
docker compose up -d db
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

La base de datos queda publicada en `127.0.0.1:5433`. Para cambiar la contraseña de desarrollo, define `POSTGRES_PASSWORD` en Compose y `DATABASE_URL` en tu entorno.

### Reproducción de Benchmarks y Diagnóstico

```powershell
.\.venv\Scripts\python.exe scripts/benchmark.py --sizes 1000 5000 10000 20000 --queries 100
.\.venv\Scripts\python.exe scripts/evaluar.py --muestra 1000
.\.venv\Scripts\python.exe scripts/evaluar_imagenes.py --muestra 500
.\.venv\Scripts\python.exe scripts/carga.py --requests 100 --concurrency 1 4 8 16
.\.venv\Scripts\python.exe scripts/ver_procesamiento_vectores.py --texto "un gato durmiendo"
```

---

## Evolución del Proyecto

1. **v1 (Base):** prototipo inicial con CLIP + FAISS exacto (`IndexFlatIP`) sobre 5 000 imágenes locales sin traducción.
2. **v2 (`v2-mejoras`):** interfaz estilo Pinterest, búsqueda visual instantánea, historial, guardados y comparación HNSW vs. Flat.
3. **v3 (`v3-cir-docker`):** búsqueda compuesta multimodal (CIR), umbral de confianza y contenerización Docker.
4. **v4 / `main` (`v4-escalabilidad-persistencia`):** migración completa a PostgreSQL + pgvector (`HNSW` + `JSONB/GIN`), traductor local MarianMT, ampliación a 20 000 imágenes, frontend responsive sin emojis y arquitectura modular `app/` + `scripts/`.
5. **v6 (`v6-vit-b16-laion2b` y `v6-rn50-openai`):** ramas aisladas por modelo y base de datos con guardia `model_info` para evaluar comparativamente 3 checkpoints CLIP en igualdad de condiciones.
