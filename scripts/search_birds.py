r"""Search the Wildlife Multimodal Search Engine using a new text query.

CSDS 305 - Query & Retrieval (first working command-line version)

Run from the project directory (PowerShell):
    python .\scripts\search_birds.py --text "a small bird with an orange-red breast"

Optional:
    python .\scripts\search_birds.py --text "a bird making a cuckoo call" --top 5

The database must already exist in data/vector_db. It is not modified.
CLIP and CLAP use DIFFERENT embedding spaces, so their ranked results
are displayed in separate sections (scores must not be compared across them).
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT / "data" / "vector_db"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
CLAP_MODEL_NAME = "laion/clap-htsat-unfused"


def normalized_vector(features, torch):
    """Convert a single model output to a normalized Python list for Chroma."""
    if not isinstance(features, torch.Tensor):
        raise TypeError("Unexpected embedding output: expected a PyTorch tensor")
    features = torch.nn.functional.normalize(features.float(), p=2, dim=-1)
    vector = features.squeeze(0).cpu().tolist()
    if len(vector) != 512:
        raise ValueError(f"Expected 512 vector dimensions, got {len(vector)}")
    return vector


def text_embedding_clip(query: str, torch):
    from transformers import CLIPModel, CLIPProcessor

    print("Loading CLIP for text/image/video search...", flush=True)
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    model = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
    model.eval()
    with torch.inference_mode():
        inputs = processor(
            text=[query], return_tensors="pt", padding=True,
            truncation=True, max_length=77,
        )
        vector = normalized_vector(model.get_text_features(**inputs), torch)
    del inputs, model, processor
    gc.collect()
    return vector


def text_embedding_clap(query: str, torch):
    from transformers import AutoTokenizer, ClapModel

    print("Loading CLAP for bird-song search...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(CLAP_MODEL_NAME)
    model = ClapModel.from_pretrained(CLAP_MODEL_NAME)
    model.eval()
    with torch.inference_mode():
        inputs = tokenizer(
            [query], return_tensors="pt", padding=True,
            truncation=True, max_length=77,
        )
        vector = normalized_vector(model.get_text_features(**inputs), torch)
    del inputs, model, tokenizer
    gc.collect()
    return vector


def print_search_results(collection, vector, top_k: int, title: str):
    """Query an HNSW collection and show the top matches with source details."""
    print(f"\n=== {title} ===")
    count = collection.count()
    if count == 0:
        print("Collection is empty.")
        return

    result = collection.query(
        query_embeddings=[vector],
        n_results=min(top_k, count),
        include=["metadatas", "documents", "distances"],
    )
    ids = result["ids"][0]
    metadatas = result["metadatas"][0]
    documents = result["documents"][0]
    distances = result["distances"][0]

    if not ids:
        print("No matches found.")
        return

    for rank, (item_id, meta, doc, distance) in enumerate(
        zip(ids, metadatas, documents, distances), start=1
    ):
        meta = meta or {}
        similarity = 1.0 - float(distance)  # Chroma cosine distance = 1 - cosine similarity
        species = meta.get("species", "unknown").replace("_", " ")
        modality = meta.get("modality", "unknown")
        source = meta.get("source_file") or meta.get("file_path", "")
        start = str(meta.get("start_seconds", "")).strip()
        end = str(meta.get("end_seconds", "")).strip()
        clip_time = f" | {start}s - {end}s" if start and end else ""
        summary = " ".join(str(doc or "").split())[:150]
        print(f"{rank}. {species} | {modality} | cosine similarity: {similarity:.3f}")
        print(f"   File: {source}{clip_time}")
        if summary:
            print(f"   Description: {summary}")
        print(f"   ID: {item_id}")


def main():
    parser = argparse.ArgumentParser(
        description="Search text, images, video frames, and bird-song clips using a text query."
    )
    parser.add_argument("--text", required=True, help="Natural-language search phrase, in English")
    parser.add_argument("--top", type=int, default=3, help="Number of matches per collection (default 3)")
    args = parser.parse_args()
    if not args.text.strip():
        parser.error("Search text cannot be empty")
    if args.top < 1:
        parser.error("--top must be at least 1")
    if not DB_PATH.is_dir():
        raise FileNotFoundError(f"Vector database not found at {DB_PATH}")

    try:
        import chromadb
        import torch
    except ImportError as error:
        print(f"Missing Python package: {error}")
        print('Install: python -m pip install chromadb "transformers==4.50.3" torch')
        sys.exit(1)

    client = chromadb.PersistentClient(path=str(DB_PATH))
    # Get the two existing collections without modifying their records.
    try:
        clip_collection = client.get_collection("wildlife_clip")
        clap_collection = client.get_collection("wildlife_audio")
    except Exception as error:
        raise RuntimeError("Expected collections wildlife_clip and wildlife_audio were not found") from error

    print(f"Search query: {args.text}")
    print(f"Database: {DB_PATH}")
    print(f"Records: CLIP={clip_collection.count()}, CLAP={clap_collection.count()}")

    clip_vector = text_embedding_clip(args.text, torch)
    print_search_results(clip_collection, clip_vector, args.top, "CLIP: text / images / video frames")

    clap_vector = text_embedding_clap(args.text, torch)
    print_search_results(clap_collection, clap_vector, args.top, "CLAP: audio recordings")

    print("\nNOTE: CLIP and CLAP results use different vector spaces.")
    print("Do not compare their similarity numbers directly or treat them as one global ranking.")
    print("This is text-to-multimedia retrieval. Image/audio upload search and the web interface are next.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        sys.exit(1)
