r"""Wildlife Multimodal Search Engine — Streamlit demonstration (CSDS 305).

Place this file in the project ROOT (beside data/ and scripts/).
Run from the project folder:
    python -m pip install streamlit
    python -m streamlit run .\streamlit_app.py

Uses the existing ChromaDB indexes WITHOUT rebuilding them.
CLIP is for text/image/video-frame retrieval; CLAP is for bird recordings.
Results in different embedding spaces are deliberately shown separately.
"""

from __future__ import annotations

import io
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import streamlit as st

PROJECT = Path(__file__).resolve().parent
DB_PATH = PROJECT / "data" / "vector_db"
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
CLAP_MODEL_NAME = "laion/clap-htsat-unfused"
AUDIO_RATE = 48_000
AUDIO_WINDOW_SECONDS = 10

st.set_page_config(page_title="Wildlife Bird Search", page_icon="🐦", layout="wide")


@st.cache_resource(show_spinner=False)
def get_collections():
    import chromadb

    client = chromadb.PersistentClient(path=str(DB_PATH))
    return client.get_collection("wildlife_clip"), client.get_collection("wildlife_audio")


@st.cache_resource(show_spinner=False)
def get_clip():
    from transformers import CLIPModel, CLIPProcessor

    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    model = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
    model.eval()
    model.to("cpu")
    return model, processor


@st.cache_resource(show_spinner=False)
def get_clap():
    from transformers import AutoFeatureExtractor, AutoTokenizer, ClapModel

    tokenizer = AutoTokenizer.from_pretrained(CLAP_MODEL_NAME)
    extractor = AutoFeatureExtractor.from_pretrained(CLAP_MODEL_NAME)
    model = ClapModel.from_pretrained(CLAP_MODEL_NAME)
    model.eval()
    model.to("cpu")
    return model, tokenizer, extractor


def unit_vector(features):
    import torch

    result = torch.nn.functional.normalize(features.float(), p=2, dim=-1)
    vector = result.squeeze(0).cpu().tolist()
    if len(vector) != 512:
        raise ValueError(f"Expected 512 values, got {len(vector)}")
    return vector


def embed_text_clip(text):
    import torch

    model, processor = get_clip()
    inputs = processor(text=[text], return_tensors="pt", padding=True,
                       truncation=True, max_length=77)
    with torch.inference_mode():
        return unit_vector(model.get_text_features(**inputs))


def embed_text_clap(text):
    import torch

    model, tokenizer, _ = get_clap()
    inputs = tokenizer([text], return_tensors="pt", padding=True,
                       truncation=True, max_length=77)
    with torch.inference_mode():
        return unit_vector(model.get_text_features(**inputs))


def embed_image(image_bytes):
    import torch
    from PIL import Image

    model, processor = get_clip()
    with Image.open(io.BytesIO(image_bytes)) as im:
        inputs = processor(images=im.convert("RGB"), return_tensors="pt")
    with torch.inference_mode():
        return unit_vector(model.get_image_features(**inputs))


def decode_audio_with_ffmpeg(path: Path):
    import imageio_ffmpeg

    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error",
               "-i", str(path), "-vn", "-ac", "1", "-ar", str(AUDIO_RATE),
               "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"]
    completed = subprocess.run(command, capture_output=True, check=False)
    if completed.returncode != 0:
        msg = completed.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(msg or "FFmpeg could not decode this audio file")
    samples = np.frombuffer(completed.stdout, dtype="<f4").copy()
    if not len(samples):
        raise ValueError("Audio file is empty")
    return samples


def embed_audio(upload):
    """Same 10-second weighted-window procedure as generate_clap_audio_embeddings.py."""
    import torch

    suffix = Path(upload.name).suffix.lower()
    if suffix not in {".wav", ".ogg", ".opus", ".mp3", ".m4a", ".flac", ".aac"}:
        raise ValueError("Please upload WAV, OGG, MP3, FLAC, M4A or AAC")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as file:
            file.write(upload.getvalue())
            tmp_path = Path(file.name)
        samples = decode_audio_with_ffmpeg(tmp_path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    model, _, extractor = get_clap()
    window_size = AUDIO_RATE * AUDIO_WINDOW_SECONDS
    vectors, weights = [], []
    for index in range(0, len(samples), window_size):
        window = samples[index:index + window_size]
        inputs = extractor(window, sampling_rate=AUDIO_RATE, return_tensors="pt")
        with torch.inference_mode():
            result = model.get_audio_features(**inputs)
            result = torch.nn.functional.normalize(result.float(), p=2, dim=-1)
        vectors.append(result.squeeze(0).cpu().numpy())
        weights.append(len(window))

    combined = np.average(np.stack(vectors), axis=0, weights=weights).astype("float32")
    length = np.linalg.norm(combined)
    if not np.isfinite(length) or length < 1e-12:
        raise ValueError("CLAP returned an invalid embedding")
    vector = (combined / length).tolist()
    if len(vector) != 512:
        raise ValueError("Unexpected audio embedding dimension")
    return vector, len(samples) / AUDIO_RATE


def search_collection(collection, vector, top_k, modality=None):
    if modality is not None:
        count = len(collection.get(where={"modality": modality}, include=["metadatas"])["ids"])
    else:
        count = collection.count()
    if count == 0:
        return []
    params = {
        "query_embeddings": [vector],
        "n_results": min(top_k, count),
        "include": ["metadatas", "documents", "distances"],
    }
    if modality is not None:
        params["where"] = {"modality": modality}
    res = collection.query(**params)
    matches = []
    for item_id, meta, doc, distance in zip(
        res["ids"][0], res["metadatas"][0], res["documents"][0], res["distances"][0]
    ):
        matches.append({
            "id": item_id,
            "metadata": meta or {},
            "document": doc or "",
            "similarity": 1.0 - float(distance),
        })
    return matches


def local_file(raw):
    """Find a dataset file on the same machine, never an external link."""
    if not raw:
        return None
    candidate = Path(str(raw))
    options = [candidate] if candidate.is_absolute() else [PROJECT / candidate]
    if not candidate.is_absolute():
        options += [PROJECT / "data" / "text" / candidate.name,
                    PROJECT / "data" / "audio" / candidate.name,
                    PROJECT / "data" / "images" / candidate.name,
                    PROJECT / "data" / "videos" / candidate.name]
    for path in options:
        if path.is_file():
            return path
    return None


def show_result(entry, number):
    meta = entry["metadata"]
    species = str(meta.get("species", "unknown")).replace("_", " ").title()
    kind = str(meta.get("modality", "unknown"))
    similarity = entry["similarity"]
    filename = str(meta.get("file_path") or meta.get("source_file") or "")
    st.markdown(f"**{number}. {species}** · {kind} · similarity **{similarity:.3f}**")
    st.caption(filename or entry["id"])

    if kind in {"image", "video"}:
        image = local_file(meta.get("file_path"))
        if image and image.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            st.image(str(image), width=290)
    elif kind == "audio":
        # Prefer the exact stored segment to playing the entire original recording.
        segment = PROJECT / "data" / "processed" / "audio_segments" / f"{entry['id']}.wav"
        sound = segment if segment.is_file() else local_file(meta.get("source_file") or meta.get("file_path"))
        if sound:
            format_map = {".wav": "audio/wav", ".ogg": "audio/ogg", ".mp3": "audio/mp3"}
            st.audio(str(sound), format=format_map.get(sound.suffix.lower(), "audio/wav"))

    if kind == "video":
        start = meta.get("start_seconds")
        end = meta.get("end_seconds")
        if start not in (None, "") and end not in (None, ""):
            st.caption(f"Video segment: {start}s – {end}s")
    if kind == "text" and entry["document"]:
        st.write(entry["document"][:450])
    elif kind != "text" and entry["document"]:
        st.caption(entry["document"][:170])
    st.divider()


def show_group(title, entries):
    st.subheader(title)
    if not entries:
        st.info("No results in this group.")
        return
    for idx, entry in enumerate(entries, 1):
        show_result(entry, idx)


def run_and_show(mode, query, top):
    clip, audio = get_collections()
    if mode == "text":
        with st.spinner("Generating CLIP text embedding..."):
            vector_clip = embed_text_clip(query)
        text_results = search_collection(clip, vector_clip, top, "text")
        image_results = search_collection(clip, vector_clip, top, "image")
        video_results = search_collection(clip, vector_clip, top, "video")
        with st.spinner("Generating CLAP text embedding..."):
            vector_audio = embed_text_clap(query)
        audio_results = search_collection(audio, vector_audio, top)
    elif mode == "image":
        with st.spinner("Generating CLIP image embedding..."):
            vector = embed_image(query)
        text_results = search_collection(clip, vector, top, "text")
        image_results = search_collection(clip, vector, top, "image")
        video_results = search_collection(clip, vector, top, "video")
        audio_results = None
    elif mode == "audio":
        with st.spinner("Generating CLAP audio embedding and searching..."):
            vector, duration = embed_audio(query)
        st.caption(f"Uploaded audio duration: {duration:.1f} seconds")
        text_results = image_results = video_results = None
        audio_results = search_collection(audio, vector, top)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if text_results is not None:
        show_group("Text documents · CLIP", text_results)
        show_group("Photographs · CLIP", image_results)
        show_group("Video frames · CLIP", video_results)
    if audio_results is not None:
        show_group("Bird recordings · CLAP", audio_results)


st.title("🐦 Wildlife Multimodal Search Engine")
st.write("CSDS 305 · Search for birds with **text, photos, or audio** using CLIP, CLAP and ChromaDB.")
st.caption("Local demonstration — all searches use the vector database on this computer.")

if not DB_PATH.is_dir():
    st.error(f"Vector database not found: {DB_PATH}. Put this app in the project ROOT.")
    st.stop()

try:
    clip_db, audio_db = get_collections()
    clip_count, audio_count = clip_db.count(), audio_db.count()
except Exception as exc:
    st.error(f"Cannot open the two ChromaDB collections: {exc}")
    st.stop()

col_a, col_b, col_c = st.columns(3)
col_a.metric("CLIP records", clip_count)
col_b.metric("CLAP records", audio_count)
col_c.metric("Total indexed", clip_count + audio_count)

with st.sidebar:
    st.header("Search settings")
    top_k = st.slider("Results per category", min_value=1, max_value=6, value=3)
    st.info("CLIP and CLAP scores are from separate embedding spaces and cannot be ranked together.")
    st.caption("For an audio query, use a short bird-song clip (~10–20 seconds) when possible.")

tab_text, tab_image, tab_audio = st.tabs(["🔎 Search by text", "🖼️ Search by image", "🎵 Search by audio"])

with tab_text:
    st.write("Describe a bird or its song in English.")
    phrase = st.text_input("Search description", value="a blackbird singing at dawn")
    if st.button("Search with text", key="go_text", type="primary"):
        if not phrase.strip():
            st.warning("Write a description first.")
        else:
            try:
                run_and_show("text", phrase.strip(), top_k)
            except Exception as exc:
                st.exception(exc)

with tab_image:
    st.write("Upload a JPG or PNG photograph. CLIP will find similar photos, texts and video frames.")
    photo = st.file_uploader("Bird photograph", type=["jpg", "jpeg", "png", "webp"], key="photo")
    if photo is not None:
        st.image(photo, width=280)
    if st.button("Search with image", key="go_image", type="primary"):
        if photo is None:
            st.warning("Upload a photo first.")
        else:
            try:
                run_and_show("image", photo.getvalue(), top_k)
            except Exception as exc:
                st.exception(exc)

with tab_audio:
    st.write("Upload a short bird recording. CLAP will find the most similar recordings.")
    recording = st.file_uploader("Bird recording", type=["wav", "ogg", "mp3", "m4a", "flac", "aac", "opus"], key="recording")
    if recording is not None:
        st.audio(recording)
    if st.button("Search with audio", key="go_audio", type="primary"):
        if recording is None:
            st.warning("Upload an audio file first.")
        else:
            try:
                run_and_show("audio", recording, top_k)
            except Exception as exc:
                st.exception(exc)

st.caption("Prototype limitation: 6 bird species, 52 indexed items. Similarity indicates retrieval relevance, not a confirmed species classification.")
