# Reportes de PinSearch: OpenCLIP ViT-B/16 LAION-2B

## Comparación de tres modelos

`comparacion_v4.json`, `comparacion_vit_b16.json` y `comparacion_rn50.json` son las mediciones del mismo evaluador `scripts/comparar_modelos.py`, con 20 000 imágenes y muestras idénticas. `comparativa_modelos.md` resume sus resultados y limitaciones. `resultados_indexacion_modelo.json` documenta el último tramo de indexación de esta rama; si se reanudó un proceso anterior, su throughput **no** representa el tiempo de las 20 000 imágenes completas.

Las mediciones se hicieron con la misma GPU. Las métricas de objetos usan categorías COCO como proxy y el coseno no es una probabilidad calibrada. Los archivos de la sección siguiente se heredaron de la base `ViT-B/32` y **no miden OpenCLIP ViT-B/16 LAION-2B**.

## Reportes heredados de base (`ViT-B/32`, 20 000 imágenes COCO)

| Archivo | Evidencia | Repetición |
| --- | --- | --- |
| `resultados_escalabilidad_pgvector.json` y `escalabilidad_pgvector.png` | 1 000, 5 000, 10 000 y 20 000 embeddings COCO reales; HNSW frente a búsqueda exacta, p50/p95, Recall@10 y tiempo de construcción | `python scripts/benchmark.py --force` |
| `resultados_evaluacion_pgvector.json` | Recuperación texto→imagen con 1 000 captions COCO: Recall@1/5/10 y MRR@10 | `python scripts/evaluar.py --muestra 1000 --force` |
| `resultados_evaluacion_imagenes.json` | Recuperación imagen→imagen con 500 consultas: acierto de categoría COCO en los primeros 1/5/10 | `python scripts/evaluar_imagenes.py --muestra 500 --force` |
| `resultados_carga.json` | API HTTP con 100 consultas distintas por nivel de concurrencia 1, 4, 8 y 16 | `python scripts/carga.py --requests 100 --concurrency 1 4 8 16 --force` |

## Referencias históricas (`reportes/historico/`)

`historico/resultados_evaluacion_imagenes_10k.json` y `historico/resultados_benchmark_pgvector.json` documentan la etapa PostgreSQL de 10 000 imágenes. `historico/resultados_benchmark.json`, `historico/resultados_evaluacion.json` y `historico/benchmark_latencia.png` pertenecen al motor FAISS/SQLite anterior de 5 000 imágenes. No deben mezclarse con la medición de 20 000.
