r"""Find bird recordings with a new audio query (CLAP + ChromaDB).

CSDS 305 - Query & Retrieval: audio-to-audio search.

From the project folder in PowerShell:
    python .\scripts\search_by_audio.py

With a new recording (WAV, OGG, MP3, FLAC, M4A, etc.):
    python .\scripts\search_by_audio.py --audio "C:\Users\you\Downloads\bird_test.mp3"

The default query uses an existing indexed audio segment to verify the pipeline.
For a more meaningful retrieval test, use a DIFFERENT recording with --audio.

This script matches generate_clap_audio_embeddings.py exactly: FFmpeg decodes
mono audio at 48 kHz, we embed 10-second windows using CLAP, average their
normalized vectors with duration weights, and normalize the final vector.
The indexed ChromaDB collection is only queried, never modified.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT / "data" / "vector_db"
SAMPLE_DIR = PROJECT / "data" / "processed" / "audio_segments"
MODEL_NAME = "laion/clap-htsat-unfused"
SAMPLE_RATE = 48_000
WINDOW_SECONDS = 10
SUPPORTED_AUDIO = {".wav", ".ogg", ".opus", ".mp3", ".m4a", ".flac", ".aac"}


def resolve_audio(argument: str | None) -> Path:
    """Choose a user-supplied sound file, or a known dataset segment for a smoke test."""
    if argument:
        path = Path(argument).expanduser()
        if not path.is_absolute():
            path = PROJECT / path
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")
        if path.suffix.lower() not in SUPPORTED_AUDIO:
            raise ValueError("Unsupported audio format. Use WAV, OGG, MP3, FLAC, or M4A.")
        return path

    if not SAMPLE_DIR.is_dir():
        raise FileNotFoundError(f"No processed audio segments found at {SAMPLE_DIR}")
    files = sorted(
        p for p in SAMPLE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO
    )
    if not files:
        raise FileNotFoundError("No sample audio found. Run process_audio.py first.")
    blackbird = [p for p in files if "common_blackbird" in p.stem.lower()]
    return blackbird[0] if blackbird else files[0]


def decode_mono_float32(audio_path: Path, ffmpeg_path: str, np):
    """Use the same FFmpeg decoding settings as the embedding-generation script."""
    command = [
        ffmpeg_path, "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(audio_path), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        error_text = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(error_text or "FFmpeg could not decode this audio file")
    samples = np.frombuffer(result.stdout, dtype="<f4").copy()
    if not len(samples):
        raise ValueError("The audio file is empty")
    return samples


def make_audio_embedding(samples, np, torch):
    """Compute the same weighted-window CLAP embedding as the saved database."""
    from transformers import AutoFeatureExtractor, ClapModel

    print("Loading CLAP audio model...", flush=True)
    extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
    model = ClapModel.from_pretrained(MODEL_NAME)
    model.eval()
    model.to("cpu")

    step = SAMPLE_RATE * WINDOW_SECONDS
    vectors, weights = [], []
    for start in range(0, len(samples), step):
        window = samples[start:start + step]
        inputs = extractor(window, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with torch.inference_mode():
            features = model.get_audio_features(**inputs)
            features = torch.nn.functional.normalize(features.float(), p=2, dim=-1)
        vectors.append(features.squeeze(0).cpu().numpy())
        weights.append(len(window))

    combined = np.average(np.stack(vectors), axis=0, weights=weights).astype("float32")
    norm = np.linalg.norm(combined)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("CLAP returned an invalid embedding")
    vector = combined / norm
    if vector.shape != (512,):
        raise ValueError(f"Expected 512-dimensional audio embedding, got {vector.shape}")
    return vector.tolist()


def main():
    parser = argparse.ArgumentParser(description="Audio-to-audio bird search using CLAP")
    parser.add_argument("--audio", help="Audio file path (default: a processed bird recording)")
    parser.add_argument("--top", type=int, default=3, help="Number of results (default: 3)")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be at least 1")

    sound_file = resolve_audio(args.audio)
    if not DB_PATH.is_dir():
        raise FileNotFoundError(f"ChromaDB not found: {DB_PATH}")

    try:
        import chromadb
        import imageio_ffmpeg
        import numpy as np
        import torch
    except ImportError as error:
        raise RuntimeError(
            f"Missing dependency: {error}. Install with: "
            'python -m pip install chromadb imageio-ffmpeg numpy torch "transformers==4.50.3"'
        ) from error

    client = chromadb.PersistentClient(path=str(DB_PATH))
    collection = client.get_collection("wildlife_audio")
    count = collection.count()
    if not count:
        raise RuntimeError("The wildlife_audio collection is empty")

    print(f"Audio query: {sound_file}")
    print(f"Audio records: {count}")
    if args.audio is None:
        print("Note: the default example is an indexed segment. This verifies the pipeline,")
        print("not independent search accuracy. Try a new recording using --audio.")
    samples = decode_mono_float32(sound_file, imageio_ffmpeg.get_ffmpeg_exe(), np)
    print(f"Audio duration: {len(samples) / SAMPLE_RATE:.2f} seconds")
    vector = make_audio_embedding(samples, np, torch)

    results = collection.query(
        query_embeddings=[vector],
        n_results=min(args.top, count),
        include=["metadatas", "documents", "distances"],
    )
    print("\n=== Similar audio recordings (CLAP) ===")
    for rank, (item_id, metadata, document, distance) in enumerate(
        zip(results["ids"][0], results["metadatas"][0],
            results["documents"][0], results["distances"][0]), start=1
    ):
        metadata = metadata or {}
        species = str(metadata.get("species", "unknown")).replace("_", " ")
        source = metadata.get("source_file") or metadata.get("file_path") or "unknown"
        start = str(metadata.get("start_seconds", "")).strip()
        end = str(metadata.get("end_seconds", "")).strip()
        time_range = f" [{start}s - {end}s]" if start and end else ""
        similarity = 1.0 - float(distance)  # Chroma cosine distance.
        print(f"{rank}. {species} | cosine similarity: {similarity:.3f}")
        print(f"   File: {source}{time_range}")
        if document:
            print(f"   Description: {' '.join(str(document).split())[:140]}")
        print(f"   ID: {item_id}")

    print("\nAudio search completed. The database was not modified.")
    print("CLIP text/images/video are excluded: they use a different embedding space.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        sys.exit(1)
