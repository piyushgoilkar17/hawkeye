# Project Notes

Notes and trade-offs from building each part of the pipeline.

## Phase 1: FFmpeg & Segmentation

- Went with logical segments (`[0, 5), [5, 10), ...`) instead of physically splitting the video with `-f segment -c copy`. Stream-copying splits only on keyframes (I-frames), which aren't spaced evenly in most dashcam/CCTV files, so physical chunks end up with weird lengths like 3.4s or 7.1s. Computing logical timestamps from `ffprobe` and using `-ss <start> -i <video> -t 5` is faster and doesn't duplicate video files on disk.
- Why 5s segments? Most road events (overtaking, someone crossing the street, stopping at a light) take around 3-6 seconds. At 1s segments we get 5x the index size and lose motion context; at 30s segments a 3-second event gets drowned out by 27 seconds of empty road when pooling frame vectors.
- Putting `-ss` before `-i` makes FFmpeg jump to the nearest keyframe in the demuxer instead of decoding from 00:00, which makes frame extraction way faster on long videos.

## Phase 2: CLIP Embeddings

- Used `openai/clip-vit-base-patch32` on `mps`. Both image and text encoders project into a 512-d space trained with contrastive loss.
- L2-normalizing all vectors right after encoding means cosine similarity is just a dot product, and averaging vectors for mean pooling doesn't get skewed by vector magnitude.

## Phase 3: ChromaDB & Pooling Comparison

- Implemented both `mean` pooling (1 vector per 5s segment) and `max_frame` pooling (all 5 frame vectors stored separately in a second collection, taking the max similarity per segment at query time).
- On the 40 test queries, `max_frame` improved Top-1 from 57.5% to 62.5% and Top-3 from 85.0% to 90.0%. Brief events get diluted when averaging 5 frames together, whereas max-over-frames catches the single frame where the vehicle is clearest.
- ChromaDB uses HNSW under the hood (`hnsw:space = cosine`), keeping vector lookup around ~0.8 ms.

## Phase 4: VLM Reranking

- Bi-encoder search (CLIP) is fast because frames are encoded once offline, but it struggles with compositional queries. For example, on `"white truck overtaking on the highway"`, CLIP ranked a white ambulance on the highway above the actual white semi-truck overtaking a blue car because both share `"white vehicle + highway"` features.
- Reranking only the top candidates with multi-frame verification pushed the ambulance down and moved the actual overtaking truck segments to #1 and #2, bringing Top-3 accuracy on the eval set to 100%.
- Added regex integer parsing (`\b(10|[0-9])\b`) with a fallback score of 5.0 so verbose VLM outputs like `"I would rate this a 7 because..."` don't break the pipeline.

## Phase 5 & 6: Clipping, API & Eval

- `cut_clip` pads matched 5s segments by 4s on each side (13s total clip) and clamps to `[0, duration]` so segments at `0-5s` or the end of the video don't fail.
- FastAPI serves both the REST endpoints (`/search`, `/stats`, `/ingest-upload`) and the web dashboard on port 8000.
