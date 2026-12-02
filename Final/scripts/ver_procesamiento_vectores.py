"""Script didáctico para visualizar paso a paso cómo se procesan y transforman los vectores."""

import argparse
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.catalogo import Catalog
from app.embeddings import DEVICE, MODEL_NAME, embed_imagenes, embed_texto, traducir_a_ingles
from app.model_config import EMBEDDING_DIM


def visualizar_proceso(texto=None, ruta_imagen=None):
    print("=" * 80)
    print(f"INSPECTOR DE PROCESAMIENTO VECTORIAL ({MODEL_NAME} + L2 + PGVECTOR)")
    print("=" * 80)

    if texto:
        print("\n[PASO 1] ENTRADA DE TEXTO:")
        print(f"  * Consulta original: '{texto}'")
        traducido = traducir_a_ingles(texto)
        if traducido.lower() != texto.lower():
            print("  * Detección de idioma: Español detectado.")
            print(f"  * Traducción neuronal (MarianMT): '{traducido}'")
        else:
            print("  * Idioma: Directo en inglés (sin necesidad de traducción).")

        print(f"\n[PASO 2] INFERENCIA Y NORMALIZACIÓN L2 ({MODEL_NAME} en {DEVICE}):")
        t0 = time.perf_counter()
        v_normalizado = embed_texto([traducido])[0]
        t_inferencia = (time.perf_counter() - t0) * 1000
        print(f"  * Tiempo de inferencia: {t_inferencia:.2f} ms")
        print(f"  * Dimensión de salida: ({EMBEDDING_DIM},)")
        print(f"  * Norma L2 verificada: {float(np.linalg.norm(v_normalizado)):.6f}")
        print(f"  * Primeros 5 valores normalizados: {v_normalizado[:5].round(4)}")

    elif ruta_imagen:
        print("\n[PASO 1] ENTRADA DE IMAGEN:")
        print(f"  * Archivo: {ruta_imagen}")
        img = Image.open(ruta_imagen).convert("RGB")
        print(f"  * Resolución original: {img.size[0]}x{img.size[1]} píxeles (RGB)")

        print(f"\n[PASO 2] INFERENCIA VISUAL Y NORMALIZACIÓN L2 ({MODEL_NAME} en {DEVICE}):")
        t0 = time.perf_counter()
        v_normalizado = embed_imagenes([img])[0]
        t_inferencia = (time.perf_counter() - t0) * 1000
        print(f"  * Tiempo de inferencia: {t_inferencia:.2f} ms")
        print(f"  * Dimensión de salida: ({EMBEDDING_DIM},)")
        print(f"  * Norma L2 verificada: {float(np.linalg.norm(v_normalizado)):.6f}")
        print(f"  * Primeros 5 valores normalizados: {v_normalizado[:5].round(4)}")

    print("\n[PASO 3] BÚSQUEDA VECTORIAL EN POSTGRESQL (pgvector con HNSW):")
    cat = Catalog()
    t0 = time.perf_counter()
    resultados = cat.search(v_normalizado, k=3, mode="hnsw")
    lat_db = (time.perf_counter() - t0) * 1000

    print(f"  * Tiempo de búsqueda en índice HNSW ({cat.count():,} imágenes): {lat_db:.2f} ms")
    print("  * Top-3 imágenes más similares encontradas:")
    for rank, r in enumerate(resultados, 1):
        dist_coseno = 1.0 - r["score"]
        print(f"     #{rank} -> {r['filename']} | Similitud Coseno: {r['score']:.4f} (Distancia: {dist_coseno:.4f})")
        print(f"         Caption: \"{r['caption'][:70]}...\"")

    print("\n" + "=" * 80)
    print("Demostración completada exitosamente.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualiza el flujo de procesamiento vectorial.")
    parser.add_argument("--texto", type=str, default="un gato durmiendo", help="Texto de consulta")
    parser.add_argument("--imagen", type=str, default=None, help="Ruta a una imagen local")
    args = parser.parse_args()

    if args.imagen:
        visualizar_proceso(ruta_imagen=args.imagen)
    else:
        visualizar_proceso(texto=args.texto)
