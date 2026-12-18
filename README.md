# HawkEye

Video forensics and incident search tool for CCTV and dashcam footage. Query raw `.mp4` videos using natural language (e.g. `"white truck overtaking on the highway"`) or a reference image and get back trimmed 10-15 second video clips.

## Overview

Scrubbing through hours of traffic or security footage manually takes too long. HawkEye indexes video files offline by breaking them into 5-second logical windows, sampling frames at 1 FPS, and storing CLIP embeddings in ChromaDB.

At search time, it runs a two-stage pipeline:
1. **Stage 1 (Retrieval):** Encodes the text/image query with CLIP (`openai/clip-vit-base-patch32`) and queries ChromaDB's HNSW index to pull the top-k candidate segments in under a millisecond.
2. **Stage 2 (Reranking):** Passes sampled frames from the candidate segments through a VLM reranker (supports Gemini Vision API or local multi-frame verification) to score each candidate from 0 to 10 and filter out false positives.
3. **Clip Cutting:** Uses FFmpeg to cut playable `.mp4` clips around the top matches with configurable padding.

## Tech Stack

- **Python 3.11**
- **FFmpeg / FFprobe** for duration probing, frame extraction, and clip cutting
- **PyTorch & Transformers** (`openai/clip-vit-base-patch32`) for image and text embeddings
- **ChromaDB** for persistent vector storage and cosine HNSW search
- **FastAPI & Uvicorn** for the REST API and web dashboard
- **Streamlit** for an alternative interactive UI

## Project Layout

```text
hawkeye/
├── app/
│   ├── static/index.html       # Web UI served by FastAPI
│   └── streamlit_app.py        # Streamlit interface
├── eval/
│   ├── queries.json            # 40 labeled test queries
│   └── run_eval.py             # Recall@k and latency benchmark script
├── scripts/
│   ├── generate_demo_videos.py # Generates synthetic test videos
│   ├── ingest.py               # Batch video indexing script
│   ├── phase1_milestone.py
│   └── phase4_compare.py
├── src/hawkeye/
│   ├── config.py
│   ├── api.py
│   ├── ingest/
│   │   ├── segmenter.py
│   │   └── frames.py
│   ├── embed/
│   │   └── clip_encoder.py
│   ├── store/
│   │   └── chroma_store.py
│   ├── search/
│   │   ├── retriever.py
│   │   └── reranker.py
│   └── clips/
│       └── clipper.py
└── tests/
    └── test_hawkeye.py
```

## Setup

Install FFmpeg if it isn't already on your system:

```bash
brew install ffmpeg
```

Create a virtual environment and install dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -e .
```

## Usage

### 1. Index videos

Drop `.mp4` files into `data/raw/` and run the ingestion script (if `data/raw/` is empty, it will generate three sample traffic videos automatically):

```bash
python scripts/ingest.py
```

### 2. Run the web server

```bash
uvicorn hawkeye.api:app --reload
```

Open `http://127.0.0.1:8000` in your browser. You can also run the Streamlit interface if you prefer:

```bash
streamlit run app/streamlit_app.py
```

### 3. Run evaluation and tests

```bash
pytest -v
python eval/run_eval.py
```

### 4. Deploy to Modal ($30/mo Free Starter Credit)

[modal_app.py](modal_app.py) packages FFmpeg, pre-cached CLIP weights, and a persistent Modal Volume (`hawkeye-data`) for uploaded videos and ChromaDB:

```bash
pip install modal
modal setup
modal deploy modal_app.py
```

## Evaluation Results

Measured across 40 labeled queries in `eval/queries.json` on Apple Silicon (`mps`):

| Method | Top-1 | Top-3 | Top-10 |
|---|---|---|---|
| CLIP only (mean pooling) | 57.5% | 85.0% | 100.0% |
| CLIP only (per-frame max) | 62.5% | 90.0% | 100.0% |
| CLIP + VLM rerank | 67.5% | 100.0% | 100.0% |

Stage latency breakdown:

| Stage | Median | p95 |
|---|---|---|
| Query embedding (CLIP) | 6.01 ms | 218.98 ms |
| ChromaDB vector search | 0.75 ms | 0.86 ms |
| Stage 2 reranking | 285.16 ms | 436.39 ms |
| FFmpeg clip cutting (`-c copy`) | 21.20 ms | 35.88 ms |

## Limitations

- **Small objects:** CLIP ViT-B/32 resizes inputs to 224x224, so small or distant objects in wide CCTV shots can get lost without higher-resolution models or object cropping.
- **Sampling rate:** 1 FPS works well for 3-5 second traffic events, but very brief events (< 1s) can fall between sampled frames.
- **Reranking latency:** Scoring candidates takes ~285 ms locally and more over network APIs, which is why we only rerank the top candidates from ChromaDB.

## Responsible Use

Only run this tool on footage you own or have permission to analyze (personal dashcams, public datasets, or authorized security feeds).
