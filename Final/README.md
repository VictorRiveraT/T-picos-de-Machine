# PinSearch: OpenCLIP ViT-B/16 LAION-2B

Esta rama nace de `main` y cambia el codificador a **OpenCLIP ViT-B/16 LAION-2B** (`ViT-B-16` / `laion2b_s34b_b88k`). PinSearch busca imágenes COCO 2017 por texto, imagen o composición (CIR). El modelo genera embeddings de **512 dimensiones** almacenados en PostgreSQL + pgvector con índice HNSW.

## Estructura del proyecto

```text
Final/
├── app/                              # Núcleo de la aplicación
│   ├── __init__.py
│   ├── model_config.py               # Identidad del modelo (ViT-B/16, 512-dim, pinsearch_vitb16:5434)
│   ├── main.py                       # API FastAPI (uvicorn app.main:app)
│   ├── catalogo.py                   # PostgreSQL + pgvector con guardia model_info y HNSW/Flat
│   ├── embeddings.py                 # OpenCLIP ViT-B/16 y traductor local MarianMT (es → en)
│   └── atributos.py                  # Extracción y agrupación de atributos COCO
├── scripts/                          # Pipeline de datos, indexación y evaluación comparativa
│   ├── descargar_dataset.py
│   ├── ampliar_dataset.py
│   ├── preparar_metadata.py
│   ├── indexar.py                    # Recalcula embeddings 512d y guarda resultados_indexacion_modelo.json
│   ├── comparar_modelos.py           # Evaluador comparativo unificado (3 modelos)
│   ├── resumir_comparativa.py        # Generador de tabla Markdown comparativa
│   ├── benchmark.py
│   ├── evaluar.py
│   ├── evaluar_imagenes.py
│   ├── carga.py
│   ├── verificar_despliegue.py
│   └── ver_procesamiento_vectores.py
├── static/
│   └── index.html                    # Interfaz web responsive
├── reportes/                         # Reportes comparativos (comparativa_modelos.md, JSONs) + historico/
├── anotaciones/
├── Dockerfile
├── docker-compose.yml                # Base exclusiva pinsearch_vitb16 (5434) y API (8003)
├── vercel.json
└── requirements.txt
```

## Datos y arquitectura

El conjunto local contiene **20 000 imágenes reales**: 5 000 de `val2017` y 15 000 de `train2017`. La tabla `images` guarda `filename`, `split`, `caption`, `attributes` (JSONB + GIN) y `embedding vector(512)`. **Todos los vectores se recalculan con este checkpoint**; la tabla `model_info` impide iniciar sobre una base de otro modelo. La base local de esta rama se llama `pinsearch_vitb16` (puerto `5434`).

## Instalación desde esta rama

Desde `Final/`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
docker compose up -d db
.\.venv\Scripts\python.exe scripts/descargar_dataset.py
.\.venv\Scripts\python.exe scripts/ampliar_dataset.py --target 20000
.\.venv\Scripts\python.exe scripts/preparar_metadata.py
.\.venv\Scripts\python.exe scripts/indexar.py
docker compose up -d --build pinsearch
.\.venv\Scripts\python.exe scripts/verificar_despliegue.py --url http://127.0.0.1:8003 --expected-count 20000
```

Abre [http://localhost:8003](http://localhost:8003). Para ejecutar desde Python local en lugar del contenedor, levanta `docker compose up -d db` y ejecuta `.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8003` (conectado por defecto a `127.0.0.1:5434/pinsearch_vitb16`).

## Comparativa y evaluación

Consulta [reportes/comparativa_modelos.md](reportes/comparativa_modelos.md) y [reportes/README.md](reportes/README.md) para ver los resultados completos frente a `ViT-B/32` (`main`) y `CLIP RN50` (`v6-rn50-openai`).
