# Running the Wildlife Search Project

This is a short guide to running my CSDS 305 project on a Windows computer. I used Python 3.12 during development.

## What is included

The GitHub repository contains the Python scripts, Streamlit app, dataset metadata and evaluation results. The original media files and local ChromaDB database are not included because they are relatively large. The 12 source text documents in `data/text/` are needed to reproduce the initial text embeddings and should be included in the repository.

## 1. Install dependencies

Open PowerShell in the project folder and run:

```powershell
python -m pip install -r requirements.txt
```

The first use of CLIP and CLAP downloads pretrained models from Hugging Face, so Internet access and additional disk space are needed.

## 2. Download and check the dataset

Check that `metadata/dataset_manifest.csv` and the 12 files in `data/text/` are present. Then run:

```powershell
python .\scripts\download_media.py
python .\scripts\check_dataset.py
```

This downloader retrieves selected images, sounds and videos from Wikimedia Commons. If a download fails, check the original links in the metadata and download the file manually. Not every external file is guaranteed to remain available.

## 3. Prepare the data

```powershell
python .\scripts\chunk_text.py
python .\scripts\process_images.py
python .\scripts\process_audio.py
python .\scripts\process_videos.py
```

These scripts produce text chunks, standardized images, audio segments and video segments/frames inside `data/processed/`.

## 4. Create embeddings and the vector database

```powershell
python .\scripts\generate_clip_embeddings.py
python .\scripts\generate_clap_audio_embeddings.py
python .\scripts\build_vector_database.py
```

In my initial dataset, the ChromaDB collections contained 43 CLIP vectors (text, images and video frames) and 9 CLAP vectors (audio), for a total of 52. The database uses HNSW with cosine distance. CLIP and CLAP are different vector spaces and are not directly comparable.

## 5. Start the application

```powershell
python -m streamlit run .\streamlit_app_v3.py
```

The application usually opens at `http://localhost:8501`. It supports text, image and audio queries and lets users add new text/PDF, image, audio and video files to the local database. Image-to-audio and audio-to-visual results are linked using species metadata rather than shared CLIP/CLAP embeddings.

## 6. Evaluation

The published evaluation results were collected on the **original 52-record index**, before new files were added through Streamlit.The evaluation script is available at `scripts/evaluate_project.py`. The published results are stored in the main repository folder as `search_evaluation.csv` and `evaluation_summary.txt`.

For the two additional tests, I used an external European robin photograph and a 15-second common blackbird recording. These test files are not part of the repository. A local re-run with different external files may give different results. The evaluation was exploratory, not a large independent benchmark.

## Notes on the local database

During subsequent upload tests I added one text document, one image, one audio recording and one video segment. My local index grew to **46 CLIP + 10 CLAP = 56 records**. A fresh reconstruction of the original dataset starts with 52, not 56. I do not include these four personal test uploads or the local database in GitHub.

If you already have a working local index, you do **not** need to run the preprocessing or indexing commands again just to start Streamlit. Use step 5.
