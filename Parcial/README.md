# Examen Parcial: Traductor Neuronal Inglés → Español con Transformer desde cero

Proyecto desarrollado para el **Examen Parcial** de **Tópicos Avanzados en Machine Learning** (UPCH, 2026-II).

> **Integrantes:** Victor Rivera Torres, Vanesa Rioja Cruz y Jesús Morales Alvarado

---

## Resumen del Proyecto

Se construyó, curó y entrenó un modelo de traducción automática neuronal **Encoder-Decoder (Transformer)** **estrictamente desde cero** (inicialización aleatoria Xavier, sin pesos ni embeddings preentrenados y con tokenizador BPE propio), utilizando un corpus paralelo inglés–español de **2 000 000 de pares** curado desde cuatro fuentes públicas.

| Elemento | Detalle |
| --- | --- |
| **Tarea** | Traducción automática Inglés → Español (`en` → `es`) |
| **Modelo** | Transformer Encoder-Decoder (PyTorch `nn.Transformer`), **22,7 M de parámetros** |
| **Inicialización** | Aleatoria (Xavier). **Sin pesos, embeddings ni tokenizadores preentrenados** |
| **Tokenizador** | BPE a nivel de bytes (*ByteLevel*), vocabulario de **16 000 tokens**, entrenado solo en train |
| **Corpus** | 2 000 000 de pares limpios (Kaggle, TED2020, News Commentary, Europarl) |
| **Descarga Dataset** | [Google Drive - Dataset (Transformer)](https://drive.google.com/drive/folders/1_63ZbrdyPn6uv4MdBPMSdKjnT8RVbI0L?usp=sharing) |
| **Particionado** | 1 995 994 Train / 2 000 Validación / 2 000 Test (semilla fija `2026`) |
| **Resultados Test** | **BLEU:** `42.98` \| **chrF++:** `64.42` \| **COMET:** `0.8653` |
| **Entorno** | Google Colab / GPU local (RTX PRO 6000 / RTX 5050) |

---

## Estructura de la Carpeta

```text
Parcial/
├── data/
│   ├── eda_avanzado.png                     # Visualizaciones del EDA del corpus
│   └── manifest.json                        # Manifiesto con conteos por fuente, rechazos y SHA-256
├── docs/
│   ├── Informe (Traductor).pdf              # Informe académico completo del parcial
│   └── Presentación (Traductor).pdf         # Diapositivas de la exposición (~12 min)
├── final report/
│   ├── report.json                          # Manifiesto de división del dataset y tokenizador
│   ├── test_final_metrics.json              # Métricas cuantitativas en test (BLEU, chrF++, BP)
│   ├── test_final_comet.json                # Métrica semántica neuronal (COMET score)
│   └── test_final_translations.jsonl        # 2 000 traducciones generadas en test
├── notebooks/
│   ├── Dataset_(Traductor).ipynb            # Extracción, normalización, filtrado, deduplicación y EDA
│   ├── Transformer_(Traductor)_300k.ipynb   # Entrenamiento de la versión Piloto (300k pares, 8 épocas)
│   └── Transformer_(Traductor)_2M.ipynb     # Entrenamiento de la versión Completa (2M pares, 15 épocas)
└── README.md
```

> **Nota sobre `pares_entrenamiento_2M.xlsx`:** debido al límite de 100 MB de GitHub, el archivo completo de ~240 MB se aloja en Google Drive: [Descargar pares_entrenamiento_2M.xlsx](https://drive.google.com/drive/folders/1_63ZbrdyPn6uv4MdBPMSdKjnT8RVbI0L?usp=sharing).

---

## 1. Construcción y Composición del Corpus

El dataset se procesó en flujo con [`notebooks/Dataset_(Traductor).ipynb`](notebooks/Dataset_(Traductor).ipynb) usando SQLite y deduplicación estricta por hashes SHA-256.

| Fuente | Leídos | Rechazo Básico | Rechazo Idioma (fastText) | Aceptados Únicos |
| --- | ---: | ---: | ---: | ---: |
| **Kaggle** (*Lonnie Qin*) | 118 964 | 686 | 4 935 | **95 532** |
| **TED2020 v1** (*OPUS*) | 416 846 | 15 092 | 10 103 | **386 501** |
| **News Commentary** (*Helsinki-NLP*) | 238 872 | 6 333 | 5 671 | **226 149** |
| **Europarl v7** (*StatMT*) | 1 965 734 | 101 807 | 16 183 | **1 805 049** |
| **Total Pool Elegible** | **2 739 416** | **123 918** | **36 892** | **2 513 231** |

- **Filtros aplicados:** normalización Unicode (NFC), 2 a 60 palabras por oración, ratio de longitud $\le 3{,}0$, limpieza de HTML/URLs, identificación de idioma fastText `lid.176` (confianza $\ge 0{,}60$) y deduplicación SHA-256 en ambos idiomas.
- **Selección final:** muestra estratificada de **2 000 000 de pares** (semilla `2026`), dividida en `1 995 994` train (6 pares excluidos por superar 128 tokens BPE), `2 000` validación y `2 000` test.

---

## 2. Arquitectura del Modelo y Entrenamiento

- **Tokenizador:** BPE *ByteLevel* de **16 000 tokens** entrenado exclusivamente en train (`<pad>`, `<bos>`, `<eos>`, `<unk>`).
- **Hiperparámetros del Transformer:** `d_model = 384`, `nhead = 6`, `4` capas Encoder / `4` capas Decoder, `d_ff = 1536`, `dropout = 0.1`, Pre-norm (`norm_first=True`), codificación posicional sinusoidal fija y embeddings compartidos entre entrada y salida del decoder (**22 709 760 parámetros**).
- **Entrenamiento:** AdamW ($\beta_1=0{,}9, \beta_2=0{,}98, \epsilon=10^{-9}$, weight decay `0.01`), Noam LR Scheduler con `2 000` pasos de warmup, *label smoothing* `0.1`, precisión mixta (FP16/BF16), *gradient clipping* a `1.0` y batch efectivo `256`.

### Comparativa Piloto (300k) vs. Versión Completa (2M)

| Métrica / Parámetro | Versión Piloto (300k) | Versión Completa (2M) |
| --- | ---: | ---: |
| **Pares de Train** | 300 000 | 1 995 994 |
| **Épocas Entrenadas** | 8 | 15 |
| **Pasos Totales** | 9 376 | 116 955 |
| **Pérdida Validación** | 1,428 | **1,213** |
| **Perplejidad Validación** | 4,170 | **3,364** |
| **BLEU (Test)** | — | **42,98** |
| **chrF++ (Test)** | — | **64,42** |
| **COMET Score (Test)** | — | **0,8653** |

---

## 3. Resultados Evaluados en Test (2 000 Pares)

Evaluación sobre el conjunto de test independiente con **Beam Search** ($\text{beam}=3, \alpha=0{,}6$), extraídos de [`final report/test_final_metrics.json`](final%20report/test_final_metrics.json) y [`final report/test_final_comet.json`](final%20report/test_final_comet.json):

- **BLEU (SacreBLEU):** `42.98` (Brevity Penalty `0.983`)
- **chrF++:** `64.42`
- **COMET Score:** `0.8653`

### Rendimiento por Longitud de Oración

| Palabras en Oración (EN) | Cantidad ($n$) | BLEU | chrF++ Medio |
| --- | ---: | ---: | ---: |
| 1 – 10 palabras | 407 | **44,30** | 63,58 |
| 11 – 20 palabras | 616 | **42,42** | 63,26 |
| 21 – 30 palabras | 533 | **42,92** | 64,25 |
| 31+ palabras | 444 | **41,85** | 64,12 |

### Ejemplos Reales del Modelo

| Entrada Inglés (`en`) | Referencia (`es`) | Traducción del Modelo | Evaluación |
| --- | --- | --- | --- |
| *But when we arrived, it was clear that there was only one story in town.* | Pero cuando llegamos, estaba claro que solo había una historia en la ciudad. | **Pero cuando llegamos, estaba claro que solo había una historia en la ciudad.** | Coincidencia exacta |
| *We also need an increase in the present limits on our coasts.* | También necesitamos un incremento de los actuales límites sobre nuestras costas. | **También necesitamos un aumento de los límites actuales en nuestras costas.** | Fluida / sinónimos |
| *I believe what he says.* | Creo lo que él dice. | **Creo lo que él dice.** | Coincidencia exacta |

---

## 4. Cómo Reproducir

1. Descarga `pares_entrenamiento_2M.xlsx` desde [Google Drive](https://drive.google.com/drive/folders/1_63ZbrdyPn6uv4MdBPMSdKjnT8RVbI0L?usp=sharing) o regenera el corpus ejecutando [`notebooks/Dataset_(Traductor).ipynb`](notebooks/Dataset_(Traductor).ipynb).
2. Ejecuta [`notebooks/Transformer_(Traductor)_2M.ipynb`](notebooks/Transformer_(Traductor)_2M.ipynb) en un entorno con GPU PyTorch para entrenar el BPE, el Transformer y generar los archivos de evaluación en `final report/`.

---

## Referencias

- Vaswani et al. (2017). *Attention Is All You Need*.
- Koehn, P. (2005). *Europarl: A Parallel Corpus for Statistical Machine Translation*.
- OPUS TED2020 · Helsinki-NLP News Commentary · Kaggle *English-Spanish Translation Dataset*.
- Post, M. (2018). *A Call for Clarity in Reporting BLEU Scores* (SacreBLEU).
- Popović, M. (2015, 2017). *chrF & chrF++*.
- Rei et al. (2020). *COMET: A Neural Framework for MT Evaluation*.
