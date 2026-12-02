"""Script didáctico para visualizar paso a paso cómo se procesan y transforman los vectores."""

import argparse
from pathlib import Path
import sys
import time
import numpy as np
import torch
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.embeddings import DEVICE, MODEL_NAME, model, processor, _normalizar, traducir_a_ingles
from app.catalogo import Catalog


def visualizar_proceso(texto=None, ruta_imagen=None):
    print("=" * 80)
    print("INSPECTOR DE PROCESAMIENTO VECTORIAL (CLIP + L2 + PGVECTOR)")
    print("=" * 80)

    if texto:
        print(f"\n[PASO 1] ENTRADA DE TEXTO:")
        print(f"  * Consulta original: '{texto}'")
        traducido = traducir_a_ingles(texto)
        if traducido.lower() != texto.lower():
            print(f"  * Detección de idioma: Español detectado.")
            print(f"  * Traducción neuronal (MarianMT): '{traducido}'")
        else:
            print(f"  * Idioma: Directo en inglés (sin necesidad de traducción).")

        print(f"\n[PASO 2] TOKENIZACIÓN (CLIP Tokenizer):")
        inputs = processor(text=[traducido], return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        tokens = inputs["input_ids"][0].tolist()
        print(f"  * Forma del tensor de tokens: {inputs['input_ids'].shape}")
        print(f"  * IDs de tokens generados: {tokens[:10]} ...")

        print(f"\n[PASO 3] PASO HACIA ADELANTE (Forward Pass por Transformer Textual de CLIP):")
        with torch.no_grad():
            t0 = time.perf_counter()
            feats_crudos = model.get_text_features(**inputs)
            t_inferencia = (time.perf_counter() - t0) * 1000
        print(f"  * Tiempo de inferencia CLIP: {t_inferencia:.2f} ms")
        print(f"  * Dimensión de salida del modelo: {feats_crudos.shape} (512 dimensiones continuas)")

        norma_cruda = float(feats_crudos.norm(dim=-1).item())
        print(f"  * Norma L2 cruda inicial (||x||): {norma_cruda:.4f}")
        print(f"  * Primeros 5 valores antes de normalizar: {feats_crudos[0][:5].cpu().numpy().round(4)}")

        print(f"\n[PASO 4] NORMALIZACIÓN L2 (Proyección a la hiperesfera unitaria S^511):")
        print(f"  * Fórmula aplicada: v = x / ||x||_2")
        v_normalizado = _normalizar(feats_crudos)[0]
        norma_final = float(np.linalg.norm(v_normalizado))
        print(f"  * Norma L2 final verificada: {norma_final:.6f}  (¡Exactamente 1.0!)")
        print(f"  * Primeros 5 valores normalizados: {v_normalizado[:5].round(4)}")

    elif ruta_imagen:
        print(f"\n[PASO 1] ENTRADA DE IMAGEN:")
        print(f"  * Archivo: {ruta_imagen}")
        img = Image.open(ruta_imagen).convert("RGB")
        print(f"  * Resolución original: {img.size[0]}x{img.size[1]} píxeles (RGB)")

        print(f"\n[PASO 2] PREPROCESAMIENTO VISUAL (Resize, Crop 224x224, Normalización ImageNet):")
        inputs = processor(images=[img], return_tensors="pt").to(DEVICE)
        print(f"  * Forma del tensor procesado: {inputs['pixel_values'].shape} (Batch=1, Canales=3, Alto=224, Ancho=224)")

        print(f"\n[PASO 3] PASO HACIA ADELANTE (Vision Transformer ViT-B/32):")
        with torch.no_grad():
            t0 = time.perf_counter()
            feats_crudos = model.get_image_features(**inputs)
            t_inferencia = (time.perf_counter() - t0) * 1000
        print(f"  * Tiempo de inferencia Vision Transformer: {t_inferencia:.2f} ms")
        print(f"  * Dimensión de salida: {feats_crudos.shape}")

        norma_cruda = float(feats_crudos.norm(dim=-1).item())
        print(f"  * Norma L2 cruda inicial (||x||): {norma_cruda:.4f}")
        print(f"  * Primeros 5 valores antes de normalizar: {feats_crudos[0][:5].cpu().numpy().round(4)}")

        print(f"\n[PASO 4] NORMALIZACIÓN L2:")
        print(f"  * Fórmula aplicada: v = x / ||x||_2")
        v_normalizado = _normalizar(feats_crudos)[0]
        norma_final = float(np.linalg.norm(v_normalizado))
        print(f"  * Norma L2 final: {norma_final:.6f}")
        print(f"  * Primeros 5 valores normalizados: {v_normalizado[:5].round(4)}")

    print(f"\n[PASO 5] BÚSQUEDA VECTORIAL EN POSTGRESQL (pgvector con HNSW):")
    cat = Catalog()
    t0 = time.perf_counter()
    resultados = cat.search(v_normalizado, k=3, mode="hnsw")
    lat_db = (time.perf_counter() - t0) * 1000

    print(f"  * Tiempo de búsqueda en índice HNSW ({cat.count():,} imágenes): {lat_db:.2f} ms")
    print(f"  * Top-3 imágenes más similares encontradas:")
    for rank, r in enumerate(resultados, 1):
        dist_coseno = 1.0 - r['score']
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
