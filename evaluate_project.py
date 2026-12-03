r"""Exploratory evaluation for CSDS 305 Wildlife Multimodal Search Engine.

Run from the project root in PowerShell:
  python .\scripts\evaluate_project.py --image "C:\Users\carlo\Downloads\robin_test.jpg" --audio "C:\Users\carlo\Downloads\blackbird_test_short.wav"

Uses the EXISTING ChromaDB database. Does not regenerate dataset embeddings
or modify the database. Writes CSV and a brief report to evaluation/.

Important: this is a SMALL, exploratory evaluation on a six-species dataset,
NOT a held-out benchmark or a generalization/accuracy claim.
"""
from __future__ import annotations

import argparse
import csv
import gc
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
DB_DIR = ROOT / "data" / "vector_db"
EVAL_DIR = ROOT / "evaluation"
CLIP_MODEL = "openai/clip-vit-base-patch32"
CLAP_MODEL = "laion/clap-htsat-unfused"

# Descriptions are deliberately not copied word-for-word from the dataset's
# example prompts. The dataset is still small and not truly held out.
VISUAL_QUERIES = [
    ("european_robin", "a small round songbird with an orange red face and chest"),
    ("common_blackbird", "a dark bird with a bright yellow beak perched on a branch"),
    ("eurasian_wren", "a tiny brown bird with a short tail held upright"),
    ("common_cuckoo", "a grey bird with a long tail and striped underside"),
    ("eurasian_blue_tit", "a colorful small garden bird with blue wings and a yellow belly"),
    ("red_winged_blackbird", "a black wetland bird with vivid red patches on its shoulders"),
]

# These queries focus on audible properties. Acoustics may not discriminate
# species reliably with only one original recording per species.
SOUND_QUERIES = [
    ("european_robin", "a clear, varied, high pitched melodic song of a small bird"),
    ("common_blackbird", "a beautiful flute like bird song with rich whistles at sunrise"),
    ("eurasian_wren", "a rapid loud birdsong with repeated sharp rattling trills"),
    ("common_cuckoo", "a bird repeating two hollow notes, cuck oo, cuck oo"),
    ("eurasian_blue_tit", "short high pitched repeated calls and chirps in the trees"),
    ("red_winged_blackbird", "a harsh buzzy gurgling bird call from a marsh"),
]

COLUMNS = [
    "test_id", "input_modality", "retrieved_modality", "expected_species",
    "query_description", "top1_species", "top1_similarity", "top1_correct",
    "expected_in_top3", "top3_species", "top3_similarities",
]


def normalize(features, torch):
    features = torch.nn.functional.normalize(features.float(), p=2, dim=-1)
    vector = features.squeeze(0).cpu().tolist()
    if len(vector) != 512:
        raise ValueError(f"Expected 512 dimensions, got {len(vector)}")
    return vector


def query_and_record(collection, vector, *, test_id, input_kind, modality,
                     expected, description, rows):
    # For CLIP, filter within a modality; CLAP collection contains audio only.
    clause = {"modality": modality} if modality != "audio" else None
    count = collection.count() if clause is None else len(
        collection.get(where=clause, include=[])["ids"]
    )
    if count == 0:
        print(f"  Skipped {modality}: no indexed records")
        return
    kwargs = {
        "query_embeddings": [vector], "n_results": min(3, count),
        "include": ["metadatas", "distances"],
    }
    if clause:
        kwargs["where"] = clause
    result = collection.query(**kwargs)
    metas = result["metadatas"][0]
    distances = result["distances"][0]
    labels = [str((m or {}).get("species", "unknown")).lower().replace(" ", "_")
              for m in metas]
    scores = [1 - float(d) for d in distances]
    hit1 = bool(labels and labels[0] == expected)
    hit3 = expected in labels
    row = {
        "test_id": test_id,
        "input_modality": input_kind,
        "retrieved_modality": modality,
        "expected_species": expected,
        "query_description": description,
        "top1_species": labels[0] if labels else "",
        "top1_similarity": f"{scores[0]:.3f}" if scores else "",
        "top1_correct": int(hit1),
        "expected_in_top3": int(hit3),
        "top3_species": " | ".join(labels),
        "top3_similarities": " | ".join(f"{x:.3f}" for x in scores),
    }
    rows.append(row)
    status = "OK" if hit1 else "MISS"
    print(f"  {modality:5s}: {status:4s} | top1={row['top1_species']:22s} "
          f"| similarity={row['top1_similarity']}", flush=True)


def evaluate_clip(collection, image_path, rows, torch):
    from transformers import CLIPModel, CLIPProcessor

    print("\nLoading CLIP (text + image)...", flush=True)
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL)
    model = CLIPModel.from_pretrained(CLIP_MODEL)
    model.eval().to("cpu")

    for i, (expected, description) in enumerate(VISUAL_QUERIES, start=1):
        print(f"\n[CLIP text {i}/6] Expect: {expected}", flush=True)
        inputs = processor(text=[description], return_tensors="pt",
                           padding=True, truncation=True, max_length=77)
        with torch.inference_mode():
            vector = normalize(model.get_text_features(**inputs), torch)
        for modality in ("text", "image", "video"):
            query_and_record(
                collection, vector, test_id=f"visual_text_{i:02d}",
                input_kind="text", modality=modality,
                expected=expected, description=description, rows=rows,
            )
        del inputs

    if image_path:
        from PIL import Image, ImageOps
        print("\n[CLIP new photograph] Expect: european_robin", flush=True)
        with Image.open(image_path) as original:
            photo = ImageOps.exif_transpose(original).convert("RGB")
            try:
                inputs = processor(images=photo, return_tensors="pt")
            finally:
                photo.close()
        with torch.inference_mode():
            vector = normalize(model.get_image_features(**inputs), torch)
        for modality in ("image", "text", "video"):
            query_and_record(
                collection, vector, test_id="new_robin_photo", input_kind="image",
                modality=modality, expected="european_robin",
                description=str(image_path), rows=rows,
            )
        del inputs
    del model, processor
    gc.collect()


def evaluate_clap(collection, audio_path, rows, torch):
    from transformers import AutoFeatureExtractor, AutoTokenizer, ClapModel

    print("\nLoading CLAP (bird-song descriptions + audio)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(CLAP_MODEL)
    model = ClapModel.from_pretrained(CLAP_MODEL)
    model.eval().to("cpu")
    for i, (expected, description) in enumerate(SOUND_QUERIES, start=1):
        print(f"\n[CLAP text {i}/6] Expect: {expected}", flush=True)
        inputs = tokenizer([description], return_tensors="pt", padding=True,
                           truncation=True, max_length=77)
        with torch.inference_mode():
            vector = normalize(model.get_text_features(**inputs), torch)
        query_and_record(
            collection, vector, test_id=f"audio_text_{i:02d}",
            input_kind="text", modality="audio", expected=expected,
            description=description, rows=rows,
        )
        del inputs

    if audio_path:
        import numpy as np
        import imageio_ffmpeg
        print("\n[CLAP new audio] Expect: common_blackbird", flush=True)
        # Reuse the exact audio decoding/10-second weighted-window logic that
        # was already verified during the command-line tests.
        import search_by_audio
        extractor = AutoFeatureExtractor.from_pretrained(CLAP_MODEL)
        signal = search_by_audio.decode_mono_float32(
            audio_path, imageio_ffmpeg.get_ffmpeg_exe(), np
        )
        step = search_by_audio.SAMPLE_RATE * search_by_audio.WINDOW_SECONDS
        vectors, weights = [], []
        for start in range(0, len(signal), step):
            window = signal[start:start+step]
            inputs = extractor(window, sampling_rate=search_by_audio.SAMPLE_RATE,
                               return_tensors="pt")
            with torch.inference_mode():
                features = model.get_audio_features(**inputs)
                features = torch.nn.functional.normalize(features.float(), p=2, dim=-1)
            vectors.append(features.squeeze(0).cpu().numpy())
            weights.append(len(window))
        mean = np.average(np.stack(vectors), axis=0, weights=weights).astype("float32")
        mean /= np.linalg.norm(mean)
        query_and_record(
            collection, mean.tolist(), test_id="new_blackbird_audio_15s",
            input_kind="audio", modality="audio", expected="common_blackbird",
            description=f"{audio_path} ({len(signal)/search_by_audio.SAMPLE_RATE:.1f}s)",
            rows=rows,
        )
    del model, tokenizer
    gc.collect()


def save_results(rows):
    EVAL_DIR.mkdir(exist_ok=True)
    csv_path = EVAL_DIR / "search_evaluation.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    summary = [
        "Wildlife Multimodal Search Engine - Exploratory Evaluation",
        "=======================================================",
        f"Test cases (modality-specific rankings): {len(rows)}",
        "\nTop-1 and Top-3 hit rates (expected species among retrieved results):",
    ]
    groups = defaultdict(list)
    for row in rows:
        key = (row["input_modality"], row["retrieved_modality"])
        groups[key].append(row)
    for (source, target), group in sorted(groups.items()):
        top1 = sum(x["top1_correct"] for x in group)
        top3 = sum(x["expected_in_top3"] for x in group)
        n = len(group)
        summary.append(
            f"  {source} -> {target}: Top-1 {top1}/{n} ({100*top1/n:.1f}%), "
            f"Top-3 {top3}/{n} ({100*top3/n:.1f}%)"
        )
    summary.extend([
        "", "IMPORTANT LIMITATIONS:",
        "- Exploratory checks only: just six species and very few records.",
        "- Source texts and prompts describe the same species. No independent held-out training/test set.",
        "- A Top-3 hit among just six species does not imply high real-world performance.",
        "- Multiple audio segments or video frames can originate from the same recording.",
        "- CLIP and CLAP cosine similarity scores are NOT directly comparable.",
        "- The new-file tests assume the external image is a robin and audio is a blackbird.",
        "- No data, embeddings or ChromaDB index were modified.",
    ])
    report_path = EVAL_DIR / "evaluation_summary.txt"
    report_path.write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n" + "\n".join(summary), flush=True)
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the local wildlife search retrieval")
    parser.add_argument("--image", type=Path,
                        help="New independent European robin image (optional)")
    parser.add_argument("--audio", type=Path,
                        help="New 10-20s common blackbird recording (optional)")
    args = parser.parse_args()
    for path in (args.image, args.audio):
        if path is not None and not path.is_file():
            parser.error(f"File not found: {path}")
    if not DB_DIR.is_dir():
        parser.error(f"ChromaDB database not found: {DB_DIR}")
    try:
        import chromadb
        import torch
    except ImportError as error:
        parser.error(f"Missing dependency: {error}; run pip install -r requirements.txt")
    client = chromadb.PersistentClient(path=str(DB_DIR))
    clip_collection = client.get_collection("wildlife_clip")
    clap_collection = client.get_collection("wildlife_audio")
    print(f"Existing index: CLIP {clip_collection.count()}, CLAP {clap_collection.count()}")
    rows = []
    evaluate_clip(clip_collection, args.image, rows, torch)
    evaluate_clap(clap_collection, args.audio, rows, torch)
    save_results(rows)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nEVALUATION ERROR: {error}", file=sys.stderr)
        sys.exit(1)
