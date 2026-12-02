# Tópicos Avanzados en Machine Learning (UPCH, 2026-II)

Repositorio integral de los entregables desarrollados para el curso **Tópicos Avanzados en Machine Learning** en la **Universidad Peruana Cayetano Heredia (UPCH, 2026-II)**.

> **Integrantes:** Jesús Morales Alvarado, Vanesa Rioja Cruz y Victor Rivera Torres

---

## Resumen de Entregables

| Evaluación | Proyecto / Tema | Enfoque Técnico Principal | Entregables y Documentación |
| --- | --- | --- | --- |
| **Práctica Calificada** | **Large-Language Models as a Cognitive Virus** | Análisis crítico y modelado dinámico poblacional (EDO, bifurcaciones, histéresis e inmunización cognitiva) | [PC/README.md](PC/README.md) · [Presentación PDF](PC/PC%20(T%C3%B3picos).pdf) |
| **Examen Parcial** | **Traductor Neuronal Inglés → Español desde cero** | Transformer Encoder-Decoder (22,7 M parámetros, BPE 16k propio, corpus limpio de 2M pares; BLEU `42.98`, COMET `0.8653`) | [Parcial/README.md](Parcial/README.md) · [Informe PDF](Parcial/docs/Informe%20(Traductor).pdf) · [Presentación PDF](Parcial/docs/Presentaci%C3%B3n%20(Traductor).pdf) |
| **Proyecto Final** | **PinSearch — Buscador Multimodal de Imágenes** | CLIP (`ViT-B/32` / `ViT-B/16` / `RN50`), MarianMT local, búsqueda compuesta (CIR), PostgreSQL + pgvector (`HNSW`), FastAPI y Docker sobre 20 000 imágenes COCO | [Final/README.md](Final/README.md) · [Reportes](Final/reportes/README.md) · [Presentación PDF](Final/docs/Presentaci%C3%B3n%20(PinSearch).pdf) |

---

## 1. Práctica Calificada (`PC/`)

Análisis y exposición del marco teórico **Large-Language Models as a Cognitive Virus**: cómo los LLMs se difunden como prácticas culturales y reconfiguran el acoplamiento cognitivo humano a escala poblacional mediante un modelo compartimental de tres estados ($U, C, D$), umbrales críticos ($\lambda_{\text{SN}}, \lambda_{\text{TC}}$), histéresis (*lock-in* tecnológico) y estrategias de inmunización cognitiva.

- Ver detalle completo en **[PC/README.md](PC/README.md)**.

---

## 2. Examen Parcial (`Parcial/`)

Construcción y entrenamiento **estrictamente desde cero** de un traductor neuronal **Transformer Encoder-Decoder** (`en` → `es`) en PyTorch (`22,7 M` de parámetros, inicialización Xavier y tokenizador BPE propio de `16 000` tokens), entrenado sobre un corpus curado de **2 000 000 de pares** (Kaggle, TED2020, News Commentary y Europarl) y evaluado sobre 2 000 oraciones de test (**BLEU `42.98`**, **chrF++ `64.42`**, **COMET `0.8653`**).

- Ver detalle completo, notebooks, métricas y enlace al dataset en **[Parcial/README.md](Parcial/README.md)**.

---

## 3. Proyecto Final (`Final/`)

**PinSearch**, sistema web responsive de búsqueda multimodal de imágenes sobre **20 000 fotografías reales de MS-COCO 2017** (`5 000 val2017` + `15 000 train2017`):
- **4 modos de búsqueda:** texto en español o inglés (traducción local MarianMT), imagen subida, búsqueda visual instantánea (`Similares`) y búsqueda compuesta imagen + texto (**CIR**).
- **Escalabilidad persistente:** PostgreSQL + **pgvector** con índice **HNSW** (`6.26 ms` p50 frente a `47.65 ms` en búsqueda exacta, `7.6×` más rápido y `100 %` de `Recall@10` respecto a la exacta) y atributos semánticos `JSONB + GIN`.
- **Comparativa de 3 backbones CLIP:** evaluación controlada sobre las mismas 20 000 imágenes y consultas entre `openai/clip-vit-base-patch32` (`main`), `OpenCLIP ViT-B/16 LAION-2B` (`v6-vit-b16-laion2b`) y `CLIP RN50 OpenAI` (`v6-rn50-openai`).

- Ver documentación técnica completa, arquitectura, API, benchmarks e instalación en **[Final/README.md](Final/README.md)**.

---

## Estructura del Repositorio

```text
.
├── PC/                     # Práctica Calificada: LLMs como virus cognitivo
│   ├── README.md
│   └── PC (Tópicos).pdf
├── Parcial/                # Examen Parcial: Traductor Transformer EN → ES (2M pares)
│   ├── README.md
│   ├── data/               # EDA y manifiesto de curación del corpus
│   ├── docs/               # Informe académico y presentación PDF
│   ├── final report/       # Métricas BLEU, chrF++, COMET y traducciones de test
│   └── notebooks/          # Pipeline de dataset y entrenamiento 300k / 2M
├── Final/                  # Proyecto Final: PinSearch Multimodal (CLIP + pgvector)
│   ├── README.md
│   ├── app/                # API FastAPI, embeddings CLIP/MarianMT y catálogo pgvector
│   ├── scripts/            # Descarga, ampliación 20k, indexación, benchmarks y evaluación
│   ├── static/             # Frontend web responsive
│   ├── reportes/           # Métricas medidas (20k) y carpeta historico/
│   ├── docs/               # Presentación final PDF
│   ├── Dockerfile
│   └── docker-compose.yml
├── .gitignore
└── README.md
```

---

## Ramas Principales del Repositorio

| Rama | Propósito |
| --- | --- |
| `main` | Versión base consolidada del repositorio completo y PinSearch con `CLIP ViT-B/32` (`512-dim`, PostgreSQL + pgvector) |
| `v4-escalabilidad-persistencia` | Espejo sincronizado de la versión base `main` (etapa PostgreSQL + pgvector, 20 000 imágenes) |
| `v6-vit-b16-laion2b` | Variante comparativa de PinSearch con `OpenCLIP ViT-B/16 LAION-2B` (`512-dim`, mayor calidad de recuperación) |
| `v6-rn50-openai` | Variante comparativa de PinSearch con `CLIP RN50 OpenAI` (`1024-dim`, mayor throughput visual por lote) |
