"""Carga incremental de embeddings CLIP, captions y atributos en PostgreSQL + pgvector."""

import argparse
import json
from pathlib import Path
import sys

from PIL import Image
from psycopg.types.json import Jsonb

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.catalogo import connect, create_vector_index, init_schema


def insert_batch(conn, entries):
    with conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO images (filename, split, caption, attributes, embedding)
            VALUES (%s, %s, %s, %s, %s) ON CONFLICT (filename) DO NOTHING""",
            entries,
        )
    conn.commit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch debe ser positivo")
    data = json.loads((BASE_DIR / "data/coco_metadata.json").read_text(encoding="utf-8"))["records"]
    image_dir = BASE_DIR / "imagenes"
    for path in image_dir.iterdir():
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            data.setdefault(
                path.name,
                {
                    "split": "custom",
                    "caption": "",
                    "attributes": {"objetos": [], "familias": [], "colores": [], "acciones": [], "escenas": []},
                },
            )
    missing = [name for name in data if not (image_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"Faltan {len(missing)} imágenes; primera: {missing[0]}")
    init_schema()
    with connect() as conn:
        existing = {r[0] for r in conn.execute("SELECT filename FROM images")}
        pending = [name for name in data if name not in existing]
        if pending:
            from app.embeddings import embed_imagenes

            for start in range(0, len(pending), args.batch):
                names = pending[start : start + args.batch]
                images = []
                for name in names:
                    with Image.open(image_dir / name) as source:
                        images.append(source.convert("RGB"))
                vectors = embed_imagenes(images)
                entries = [
                    (
                        name,
                        data[name]["split"],
                        data[name]["caption"],
                        Jsonb(data[name]["attributes"]),
                        vector,
                    )
                    for name, vector in zip(names, vectors)
                ]
                insert_batch(conn, entries)
                print(f"Nuevos embeddings: {min(start + args.batch, len(pending))}/{len(pending)}", flush=True)
        count = conn.execute("SELECT count(*) FROM images").fetchone()[0]
    create_vector_index()
    print(f"PostgreSQL listo: {count} imágenes con embeddings y atributos.")


if __name__ == "__main__":
    main()
