r"""Search the Wildlife Multimodal Search Engine using a bird photograph.

CSDS 305 - Query & Retrieval: image-to-text/image/video (CLIP).

Run from the project directory in Windows PowerShell:
    python .\scripts\search_by_image.py

The default test uses an existing processed dataset photo (prefer robin).
For a new independent photo:
    python .\scripts\search_by_image.py --image "C:\Users\you\Pictures\bird.jpg"

Use the SAME CLIP model as the embeddings already stored in ChromaDB.
CLAP audio is not searched because CLIP image features and CLAP audio
features live in DIFFERENT vector spaces.
The existing ChromaDB collections are never modified.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT / "data" / "vector_db"
SAMPLE_DIR = PROJECT / "data" / "processed" / "images"
MODEL_NAME = "openai/clip-vit-base-patch32"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def resolve_image(path_argument: str | None) -> Path:
    """Use a supplied image or automatically choose a dataset test image."""
    if path_argument:
        candidate = Path(path_argument).expanduser()
        if not candidate.is_absolute():
            candidate = PROJECT / candidate
        if not candidate.is_file():
            raise FileNotFoundError(f"Image file not found: {candidate}")
        if candidate.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError("Unsupported image file. Try JPG, PNG, or WEBP.")
        return candidate

    if not SAMPLE_DIR.is_dir():
        raise FileNotFoundError(f"Processed images not found: {SAMPLE_DIR}")
    images = sorted(p for p in SAMPLE_DIR.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise FileNotFoundError("No processed photos found. Run process_images.py first.")
    robin = [p for p in images if "european_robin" in p.stem.lower()]
    return robin[0] if robin else images[0]


def make_image_embedding(image_path: Path, torch) -> list[float]:
    from PIL import Image, ImageOps
    from transformers import CLIPModel, CLIPProcessor

    print("Loading the existing CLIP model...", flush=True)
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model = CLIPModel.from_pretrained(MODEL_NAME)
    model.eval()
    with Image.open(image_path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        try:
            inputs = processor(images=image, return_tensors="pt")
        finally:
            image.close()
    with torch.inference_mode():
        features = model.get_image_features(**inputs)
        vector = torch.nn.functional.normalize(features.float(), p=2, dim=-1)
    result = vector.squeeze(0).cpu().tolist()
    if len(result) != 512:
        raise RuntimeError(f"Expected 512 dimensions, found {len(result)}")
    return result


def print_results(collection, vector: list[float], kind: str, n: int):
    """Retrieve nearest neighbors only among records of one modality."""
    matches = collection.get(where={"modality": kind}, include=["metadatas"])
    count = len(matches["ids"])
    print(f"\n=== Similar {kind} results ({count} indexed) ===")
    if not count:
        print("No indexed items of this modality.")
        return

    results = collection.query(
        query_embeddings=[vector],
        where={"modality": kind},
        n_results=min(n, count),
        include=["metadatas", "documents", "distances"],
    )
    for rank, (item_id, metadata, document, distance) in enumerate(
        zip(results["ids"][0], results["metadatas"][0],
            results["documents"][0], results["distances"][0]), start=1
    ):
        metadata = metadata or {}
        species = str(metadata.get("species", "unknown")).replace("_", " ")
        file_path = metadata.get("file_path") or metadata.get("source_file") or "unknown"
        start = str(metadata.get("start_seconds", "")).strip()
        end = str(metadata.get("end_seconds", "")).strip()
        times = f" [{start}s - {end}s]" if start and end else ""
        similarity = 1.0 - float(distance)  # Cosine distance in ChromaDB.
        print(f"{rank}. {species} | cosine similarity: {similarity:.3f}")
        print(f"   File: {file_path}{times}")
        if document:
            print(f"   Description: {' '.join(str(document).split())[:130]}")
        print(f"   ID: {item_id}")


def main():
    parser = argparse.ArgumentParser(description="Bird image-to-text/image/video retrieval using CLIP")
    parser.add_argument("--image", help="Path to a bird photo; defaults to an existing processed sample")
    parser.add_argument("--top", type=int, default=3, help="Results per modality (default 3)")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be at least 1")
    image_path = resolve_image(args.image)
    if not DB_PATH.is_dir():
        raise FileNotFoundError(f"ChromaDB not found: {DB_PATH}")

    try:
        import chromadb
        import torch
    except ImportError as error:
        raise RuntimeError(
            f"Missing package: {error}. Install with python -m pip install chromadb torch"
        ) from error

    client = chromadb.PersistentClient(path=str(DB_PATH))
    collection = client.get_collection("wildlife_clip")
    print(f"Image query: {image_path}")
    print(f"CLIP records: {collection.count()}")
    if args.image is None:
        print("Note: this is a dataset image already indexed. This tests the pipeline,")
        print("not independent retrieval accuracy. Try a new photo later.")

    vector = make_image_embedding(image_path, torch)
    for modality in ("image", "text", "video"):
        print_results(collection, vector, modality, args.top)

    print("\nImage search completed. The database was not modified.")
    print("Audio is excluded from this query: it uses the separate CLAP space.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        sys.exit(1)
