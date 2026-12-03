r"""Wildlife Multimodal Search Engine — cross-modal prototype (CSDS 305).

Place this file in the project ROOT (beside data/ and scripts/).
Run from the project folder:
    python -m pip install streamlit pypdf
    python -m streamlit run .\streamlit_app_v3.py

Reuses the existing ChromaDB indexes without rebuilding them; new uploads are added only after confirmation.
CLIP is for text/image/video-frame retrieval; CLAP is for bird recordings.
CLIP and CLAP stay in separate vector spaces. For image/audio queries,
additional results are linked by shared species metadata (not vector similarity).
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




def linked_by_species(collection, species, modality, top_k):
    """Find files with the same species label, NOT a cross-model similarity search.

    This uses stored metadata only. No vectors are compared between CLIP and CLAP.
    It also avoids writing to the existing index.
    """
    if not species or species == "unknown":
        return []
    found = collection.get(
        where={"species": species}, include=["metadatas", "documents"]
    )
    results = []
    for item_id, meta, doc in zip(found["ids"], found["metadatas"], found["documents"]):
        meta = meta or {}
        if meta.get("modality") != modality:
            continue
        results.append({"id": item_id, "metadata": meta,
                        "document": doc or "", "similarity": None})
    results.sort(key=lambda item: item["id"])
    return results[:top_k]


def show_link_note(source, species):
    st.info(
        f"Related files below use the species label **{species.replace('_', ' ').title()}** "
        f"from the top {source} match. These are metadata links, not "
        "CLIP–CLAP vector comparisons. If the first match is wrong, these related "
        "files can also be wrong."
    )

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


def show_result(entry, number, linked=False):
    meta = entry["metadata"]
    species = str(meta.get("species", "unknown")).replace("_", " ").title()
    kind = str(meta.get("modality", "unknown"))
    similarity = entry["similarity"]
    filename = str(meta.get("file_path") or meta.get("source_file") or "")
    if linked:
        st.markdown(f"**{number}. {species}** · {kind} · linked by species metadata")
    else:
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
        video_clip = local_file(meta.get("video_segment"))
        if video_clip and video_clip.suffix.lower() in {".mp4", ".webm"}:
            st.video(str(video_clip))
        start = meta.get("start_seconds")
        end = meta.get("end_seconds")
        if start not in (None, "") and end not in (None, ""):
            st.caption(f"Video segment: {start}s – {end}s")
    if kind == "text" and entry["document"]:
        st.write(entry["document"][:450])
    elif kind != "text" and entry["document"]:
        st.caption(entry["document"][:170])
    st.divider()


def show_group(title, entries, linked=False):
    st.subheader(title)
    if not entries:
        st.info("No results in this group.")
        return
    for idx, entry in enumerate(entries, 1):
        show_result(entry, idx, linked=linked)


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
        # The image query uses CLIP. Audio results below are attached using
        # the top IMAGE match's species tag (not cross-model similarity).
        audio_results = None
        species = image_results[0]["metadata"].get("species") if image_results else None
        linked_audio = linked_by_species(audio, species, "audio", top) if species else []
    elif mode == "audio":
        with st.spinner("Generating CLAP audio embedding and searching..."):
            vector, duration = embed_audio(query)
        st.caption(f"Uploaded audio duration: {duration:.1f} seconds")
        text_results = image_results = video_results = None
        audio_results = search_collection(audio, vector, top)
        # Audio query: CLAP ranks audio, and species metadata connects other media.
        species = audio_results[0]["metadata"].get("species") if audio_results else None
        linked_text = linked_by_species(clip, species, "text", top) if species else []
        linked_images = linked_by_species(clip, species, "image", top) if species else []
        linked_video = linked_by_species(clip, species, "video", top) if species else []
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if text_results is not None:
        show_group("Text documents · CLIP", text_results)
        show_group("Photographs · CLIP", image_results)
        show_group("Video frames · CLIP", video_results)
    if audio_results is not None:
        show_group("Bird recordings · CLAP", audio_results)

    if mode == "image" and linked_audio:
        st.subheader("Related audio · species metadata")
        show_link_note("image", species)
        for index, entry in enumerate(linked_audio, 1):
            show_result(entry, index, linked=True)
    if mode == "audio" and species:
        st.subheader("Related images, text and videos · species metadata")
        show_link_note("audio", species)
        show_group("Related photographs", linked_images, linked=True)
        show_group("Related text documents", linked_text, linked=True)
        show_group("Related video frames", linked_video, linked=True)


# --- Add new source files to the two existing collections ---
# These files stay on the student's computer. CLIP and CLAP are not mixed.
import hashlib
import math
import re

UPLOAD_ROOT = PROJECT / "data" / "user_uploads"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_MEDIA_SECONDS = 180
CHUNK_WORDS = 100
OVERLAP_WORDS = 20


def readable_name(filename):
    # Keep only a plain filename, not a path supplied by the browser.
    clean = str(filename).replace("\\", "/").split("/")[-1]
    return re.sub(r"[^A-Za-z0-9._-]", "_", clean)[:90] or "uploaded_file"


def relative_path(path):
    return path.relative_to(PROJECT).as_posix()


def save_raw(content, digest, extension):
    folder = UPLOAD_ROOT / "originals"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{digest}{extension}"
    if not path.exists():
        path.write_bytes(content)
    return path


def text_chunks(text):
    words = text.split()
    if not words:
        raise ValueError("This file has no readable text")
    step = CHUNK_WORDS - OVERLAP_WORDS
    return [" ".join(words[i:i + CHUNK_WORDS])
            for i in range(0, len(words), step) if i < len(words)]


def read_text(content, extension):
    if extension == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as error:
            raise ValueError("PDF support requires: python -m pip install pypdf") from error
        reader = PdfReader(io.BytesIO(content))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        if not text.strip():
            raise ValueError("This PDF has no selectable text. Scanned PDFs are not supported")
        return text
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("cp1252")


def ffmpeg_process(arguments, *, get_output=False):
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    result = subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", *arguments],
                            capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise ValueError(result.stderr.strip()[-800:] or "FFmpeg could not process this file")
    return result


def media_duration(path):
    import imageio_ffmpeg
    result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-i", str(path)],
                            capture_output=True, text=True, check=False)
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", result.stderr)
    if match is None:
        raise ValueError("Could not detect the audio/video duration")
    hh, mm, ss = match.groups()
    seconds = 3600 * int(hh) + 60 * int(mm) + float(ss)
    if seconds <= 0:
        raise ValueError("The media file is empty")
    if seconds > MAX_MEDIA_SECONDS:
        raise ValueError("For this prototype, upload an audio/video file of 3 minutes or less")
    return seconds


def segment_bounds(duration):
    count = max(1, math.ceil(duration / 30))
    return [(duration * i / count, duration * (i + 1) / count)
            for i in range(count)]


def file_metadata(species, modality, path, original, source_path=None,
                  start="", end="", **extra):
    data = {
        "species": species, "modality": modality,
        "file_path": relative_path(path),
        "source_file": relative_path(source_path or path),
        "start_seconds": str(start), "end_seconds": str(end),
        "embedding_space": "clap_audio_text" if modality == "audio" else "clip_text_image_video",
        "original_name": original,
        "origin": "streamlit_upload",
    }
    data.update(extra)
    return data


def build_entries(upload, species):
    """Prepare embeddings first, then let the caller insert into ChromaDB."""
    original = readable_name(upload.name)
    ext = Path(original).suffix.lower()
    allowed_text = {".txt", ".md", ".pdf"}
    allowed_image = {".jpg", ".jpeg", ".png", ".webp"}
    allowed_audio = {".wav", ".mp3", ".ogg", ".m4a", ".flac", ".aac", ".opus"}
    allowed_video = {".mp4", ".webm", ".mov", ".mkv", ".avi", ".ogv"}
    if ext not in allowed_text | allowed_image | allowed_audio | allowed_video:
        raise ValueError("Unsupported file type")
    content = upload.getvalue()
    if not content:
        raise ValueError("The uploaded file is empty")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("For this prototype, files must be at most 25 MB")
    digest = hashlib.sha256(content).hexdigest()[:20]
    modality = ("text" if ext in allowed_text else "image" if ext in allowed_image
                else "audio" if ext in allowed_audio else "video")
    records = []
    raw_path = save_raw(content, digest, ext)

    def add(vector, document, meta, index):
        records.append({
            "id": f"uploaded_{modality}_{digest}_{index:03d}",
            "embedding": vector,
            "metadata": meta,
            "document": document,
        })

    if modality == "text":
        plain_text = read_text(content, ext)
        for i, chunk in enumerate(text_chunks(plain_text), 1):
            add(embed_text_clip(chunk), chunk,
                file_metadata(species, modality, raw_path, original), i)

    elif modality == "image":
        add(embed_image(content), f"User photograph of {species.replace('_', ' ')}",
            file_metadata(species, modality, raw_path, original), 1)

    elif modality == "audio":
        duration = media_duration(raw_path)
        folder = UPLOAD_ROOT / "audio_segments"
        folder.mkdir(parents=True, exist_ok=True)
        for i, (start, end) in enumerate(segment_bounds(duration), 1):
            segment = folder / f"{digest}_{i:03d}.wav"
            if not segment.exists():
                ffmpeg_process(["-y", "-ss", f"{start:.3f}", "-i", str(raw_path),
                                "-t", f"{end-start:.3f}", "-vn", "-ac", "1",
                                "-ar", "16000", "-c:a", "pcm_s16le", str(segment)])
            with segment.open("rb") as handle:
                wav_bytes = handle.read()
            prepared = io.BytesIO(wav_bytes)
            prepared.name = segment.name
            vector, _ = embed_audio(prepared)
            add(vector, f"Bird recording of {species.replace('_', ' ')}",
                file_metadata(species, modality, segment, original,
                              source_path=segment, original_file=relative_path(raw_path),
                              start=f"{start:.2f}", end=f"{end:.2f}"), i)

    elif modality == "video":
        duration = media_duration(raw_path)
        frames_folder = UPLOAD_ROOT / "video_frames"
        clips_folder = UPLOAD_ROOT / "video_segments"
        frames_folder.mkdir(parents=True, exist_ok=True)
        clips_folder.mkdir(parents=True, exist_ok=True)
        for i, (start, end) in enumerate(segment_bounds(duration), 1):
            midpoint = (start + end) / 2
            frame = frames_folder / f"{digest}_{i:03d}.jpg"
            clip = clips_folder / f"{digest}_{i:03d}.mp4"
            if not frame.exists():
                ffmpeg_process(["-y", "-ss", f"{midpoint:.3f}", "-i", str(raw_path),
                                "-frames:v", "1", "-vf", "scale=640:-2", "-q:v", "3", str(frame)])
            if not clip.exists():
                ffmpeg_process(["-y", "-ss", f"{start:.3f}", "-i", str(raw_path),
                                "-t", f"{end-start:.3f}",
                                "-map", "0:v:0", "-map", "0:a:0?",
                                "-vf", "scale=640:-2", "-c:v", "libx264",
                                "-preset", "veryfast", "-crf", "29", "-pix_fmt", "yuv420p",
                                "-c:a", "aac", "-movflags", "+faststart", str(clip)])
            add(embed_image(frame.read_bytes()),
                f"Video segment of {species.replace('_', ' ')} ({start:.1f}-{end:.1f}s)",
                file_metadata(species, modality, frame, original,
                              source_path=raw_path, video_segment=relative_path(clip),
                              start=f"{start:.2f}", end=f"{end:.2f}"), i)
    return modality, records


def add_records_to_database(modality, records):
    clip_db, audio_db = get_collections()
    collection = audio_db if modality == "audio" else clip_db
    ids = [entry["id"] for entry in records]
    found = set(collection.get(ids=ids, include=[])["ids"])
    fresh = [entry for entry in records if entry["id"] not in found]
    if fresh:
        collection.upsert(
            ids=[item["id"] for item in fresh],
            embeddings=[item["embedding"] for item in fresh],
            metadatas=[item["metadata"] for item in fresh],
            documents=[item["document"] for item in fresh],
        )
    return len(fresh), len(found), clip_db.count(), audio_db.count()


def add_files_panel():
    st.write("Add a new TXT, Markdown, PDF, photograph, audio or video file to the local index.")
    st.caption("Choose the correct species yourself. The app does not identify or verify the bird species when adding a file.")
    new_file = st.file_uploader(
        "New file to index", type=["txt", "md", "pdf", "jpg", "jpeg", "png", "webp",
                                   "wav", "mp3", "ogg", "m4a", "flac", "aac", "opus",
                                   "mp4", "webm", "mov", "mkv", "avi", "ogv"],
        key="ingest_new_file",
    )
    species_names = ["european_robin", "common_blackbird", "eurasian_wren",
                     "common_cuckoo", "eurasian_blue_tit", "red_winged_blackbird", "unknown"]
    species = st.selectbox("Species label", species_names, format_func=lambda x: x.replace("_", " ").title())
    if st.button("Add file to vector database", type="primary", key="start_ingestion"):
        if new_file is None:
            st.warning("Select a file first")
            return
        try:
            with st.spinner("Processing the file and generating embeddings..."):
                modality, records = build_entries(new_file, species)
                inserted, existing, clip_now, audio_now = add_records_to_database(modality, records)
            if inserted:
                st.success(f"Indexed {inserted} new {modality} record(s). Current database: {clip_now} CLIP + {audio_now} CLAP = {clip_now + audio_now} records.")
            else:
                st.info("This file was already indexed. No duplicate records were added.")
            if existing:
                st.caption(f"{existing} record(s) already existed and were kept unchanged.")
            st.caption("Files are saved under data/user_uploads/ on your computer. The original 52 records were not replaced.")
        except Exception as exc:
            st.error(f"Could not index this file: {exc}")



st.title("🐦 Wildlife Multimodal Search Engine")
st.write("CSDS 305 · Search for birds with **text, photos, or audio** using CLIP, CLAP and ChromaDB. Image/audio results can be linked across collections by their species labels.")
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
    st.info("CLIP and CLAP are separate embedding spaces. For image and audio queries, extra files can be linked using their species metadata (not cross-model similarity).")
    st.caption("For an audio query, use a short bird-song clip (~10–20 seconds) when possible.")

tab_text, tab_image, tab_audio, tab_add = st.tabs(["🔎 Search by text", "🖼️ Search by image", "🎵 Search by audio", "➕ Add new file"])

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
    st.write("Upload a photograph. CLIP ranks photos, texts and video frames. The app also shows related recordings using the top image match species label.")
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
    st.write("Upload a short bird recording. CLAP ranks recordings, then the app uses the top audio match species label to find related photos, texts and video frames.")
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

with tab_add:
    add_files_panel()

st.caption("Prototype limitation: 6 labeled species initially, and a small local dataset. Similarity means retrieval relevance, not confirmed classification. Species links are metadata-based; CLIP and CLAP embeddings are not unified.")
