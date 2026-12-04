
# Wildlife Multimodal Semantic Search Engine

**Course:** CSDS 305 — Files, Indexes and Access Structures for Big Data  
**Project:** Multimodal semantic search for bird species  
**Status:** Working local prototype with search, file uploads, and exploratory evaluation. The final PDF report is being prepared separately.

## Project overview

For this project, I built a local search engine that retrieves related wildlife files using text descriptions, photographs, and bird recordings. I chose six bird species so I could collect different media types for the same subjects and compare the retrieval results.

The application uses **CLIP** for text, images, and video frames; **CLAP** for audio; **ChromaDB** for vector storage; and **Streamlit** for the user interface. The vector collections use **HNSW** with cosine distance.

## Dataset and preprocessing

The original dataset contains **30 source files** across six bird species: European robin, common blackbird, Eurasian wren, common cuckoo, Eurasian blue tit, and red-winged blackbird.

| Data type | Original files | Processed records |
| --- | ---: | ---: |
| Text | 12 documents | 24 overlapping text chunks |
| Images | 6 photographs | 6 standardized images |
| Audio | 6 recordings | 9 audio segments |
| Video | 6 videos | 13 segments with representative frames |
| **Total** | **30** | **52** |

I saved the species labels and source information in `metadata/`. The 12 source text files are included in `data/text/`. Large original media files and processed files are not committed to GitHub.

## Embeddings and vector database

I used two pretrained models:

- **CLIP (`openai/clip-vit-base-patch32`):** 43 embeddings of 512 dimensions for text chunks, images, and video frames.
- **CLAP (`laion/clap-htsat-unfused`):** 9 embeddings of 512 dimensions for audio segments.

The original ChromaDB index has **52 records** in two collections:

- `wildlife_clip`: 43 records
- `wildlife_audio`: 9 records

Both collections use cosine distance and an HNSW approximate nearest-neighbor index. I also stored metadata such as species, modality, source file, and segment information so the application can display the retrieved content.

**Important limitation:** CLIP and CLAP do **not** share a unified embedding space. Even though their vectors have 512 dimensions, they cannot be directly compared to each other. The application links some audio and visual results using their shared **species metadata** instead.

## Streamlit application

The final application is **`streamlit_app_v3.py`**. It has four tabs:

1. **Search by text:** Generate a CLIP text embedding to search texts, images, and video frames, and a CLAP text embedding to search recordings.
2. **Search by image:** Use CLIP to rank related photos, texts, and video frames. Related audio recordings are linked using the species label of the top image match.
3. **Search by audio:** Use CLAP to find similar recordings. Related photos, texts, and video frames are linked using the species label of the top audio match.
4. **Add new file:** Upload a TXT, Markdown, PDF, image, audio, or video file, process it, create embeddings, and add the new records to ChromaDB.

When uploading a new file, **the user selects the species label manually**. The program performs similarity retrieval; it is not a verified bird-species classifier. Uploaded files are stored locally under `data/user_uploads/`.

I tested the upload feature with one new text document, one image, one audio recording, and one video. After these tests, my **local** database contained **46 CLIP + 10 CLAP = 56 records**. These four test uploads are not included in the GitHub repository, so rebuilding the original dataset produces **52**, not 56, records.

## How to run the application

I developed and tested the project on **Windows with Python 3.12**.

Open PowerShell in the project folder and install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

If you already have the processed dataset and the ChromaDB index in `data/vector_db/`, start the app with:

```powershell
python -m streamlit run .\streamlit_app_v3.py
```

Streamlit normally opens at `http://localhost:8501`.

**A new GitHub clone will not have the original media, processed files, or local vector index.** To create them, first follow the full setup instructions in **[REPRODUCE_PROJECT.md](REPRODUCE_PROJECT.md)**. The pipeline runs the following scripts in order:

```powershell
python .\scripts\download_media.py
python .\scripts\check_dataset.py
python .\scripts\chunk_text.py
python .\scripts\process_images.py
python .\scripts\process_audio.py
python .\scripts\process_videos.py
python .\scripts\generate_clip_embeddings.py
python .\scripts\generate_clap_audio_embeddings.py
python .\scripts\build_vector_database.py
```

The first embedding run downloads pretrained model weights. Downloads from Wikimedia Commons can sometimes fail or become unavailable; source references are recorded in `metadata/`. A full installation and reconstruction on a separate computer has **not** been independently verified.

## Evaluation

I performed **28 exploratory retrieval checks** on the original **52-record** database, before adding the four files through Streamlit.

| Metric | Result |
| --- | ---: |
| Top-1: expected species ranked first | 20/28 (71.4%) |
| Top-3: expected species within first three results | 24/28 (85.7%) |

CLIP-based retrieval generally performed better than text-to-audio searches. I also tried an external European robin image and a short common blackbird recording. These were external test files at the time of the evaluation, but were later uploaded into my local index. Repeating those searches now is therefore **not an independent unseen-file test**.

The results are preliminary because the dataset is small, some text queries resemble the source documents, and the evaluation is not a large independent benchmark. Similarity scores describe embedding proximity, **not** classification probabilities.

- Evaluation code: `scripts/evaluate_project.py`
- Results: `search_evaluation.csv`
- Summary: `evaluation_summary.txt`

## Repository structure

- `scripts/`: media download, preprocessing, embedding generation, vector indexing, search tools, and evaluation code.
- `data/text/`: 12 original text documents.
- `metadata/`: source references, licenses, and dataset information.
- `streamlit_app_v3.py`: final Streamlit user interface and file ingestion.
- `requirements.txt`: Python dependencies.
- `REPRODUCE_PROJECT.md`: step-by-step setup and reconstruction instructions.
- `search_evaluation.csv` and `evaluation_summary.txt`: exploratory evaluation results.
- `Wildlife_Multimodal_Search_CSDS305.ipynb`: earlier development checkpoint; it does not represent the final Streamlit functionality.

## Limitations and possible improvements

The main limitations are the small six-species dataset, separate CLIP and CLAP embedding spaces, species-metadata-based linking, and limited independent evaluation. Metadata links depend on the correctness of the top result and the species labels entered by users. Audio retrieval can also be sensitive to recording length.

In a future version, I would use a larger dataset, run more independent test queries, and investigate a shared embedding model or a learned alignment between audio and visual embeddings. This could support genuine vector-based retrieval across all four modalities instead of metadata links.

## Data sources and licensing

The dataset uses selected media from Wikimedia Commons. The relevant source links and attribution information are recorded under `metadata/`. Original images, recordings, videos, processed media, model weights, and the local ChromaDB index are not included in this repository. Source availability and licensing conditions should be checked before downloading or redistributing original files.
