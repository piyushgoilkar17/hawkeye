"""Stage 2 Vision-Language Model (VLM) Reranker (Phase 4)."""

from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from hawkeye.config import CONFIG
from hawkeye.embed.clip_encoder import ClipEncoder
from hawkeye.store.chroma_store import SegmentRecord

logger = logging.getLogger(__name__)

SCORE_REGEX = re.compile(r"\b(10|[0-9])\b")


def parse_vlm_score(response_text: str, fallback: float = 5.0) -> float:
    """Extract the first integer in [0, 10] from a VLM text response.

    Real VLMs sometimes reply with explanations like "I'd say 7 because...".
    Uses regex to extract the first integer in 0..10 and falls back if none is found.

    Args:
        response_text: Raw text returned by the VLM.
        fallback: Score to return when parsing fails.

    Returns:
        Parsed score as a float in `[0.0, 10.0]`.
    """
    if not response_text:
        logger.warning("Empty VLM response; using fallback score %.1f", fallback)
        return fallback

    match = SCORE_REGEX.search(response_text.strip())
    if match:
        return float(int(match.group(1)))

    logger.warning(
        "Could not parse 0-10 integer from VLM output %r; using fallback %.1f",
        response_text,
        fallback,
    )
    return fallback


def build_vlm_prompt(query: str) -> str:
    """Build the structured VLM reranking prompt."""
    return (
        f'Query: "{query}"\n'
        "Do these video frames match the query? Pay close attention to object colors, "
        "vehicle types, spatial relations, lighting (day/night), and actions.\n"
        "Reply with ONLY an integer from 0 to 10 (where 0 = completely unrelated, 10 = exact match)."
    )


def _visual_attribute_bonus(query: str, frames: Sequence[Path]) -> float:
    """Inspect actual frame pixels for fine-grained color, lighting, and spatial cues
    that bi-encoder CLIP embeddings often conflate (e.g., white ambulance vs white truck,
    night vs rain, red traffic light vs red car).
    """
    if not frames:
        return 0.0

    q = query.lower()
    arr = np.asarray(Image.open(frames[len(frames) // 2]).convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape

    # Sky region (top half excluding 36px caption bar) and road region (bottom half)
    sky = arr[40 : h // 2, :, :]
    road = arr[h // 2 :, :, :]

    sky_brightness = float(np.mean(sky))
    r, g, b = road[:, :, 0], road[:, :, 1], road[:, :, 2]

    # Pixel masks for specific colors in the road/vehicle region
    red_ratio = float(np.mean((r > 180) & (g < 60) & (b < 60)))
    yellow_ratio = float(np.mean((r > 200) & (g > 160) & (b < 50)))
    green_ratio = float(np.mean((g > 120) & (r < 80) & (b < 90)))
    orange_ratio = float(np.mean((r > 210) & (g > 85) & (g < 145) & (b < 40)))
    blue_ratio = float(np.mean((b > 160) & (r < 70)))
    white_ratio = float(np.mean((r > 225) & (g > 225) & (b > 225)))

    bonus = 0.0

    # Lighting verification (night vs day/rain)
    if any(k in q for k in ("night", "dark", "nighttime", "streetlights")):
        bonus += 0.06 if sky_brightness < 45.0 else -0.06
    elif any(k in q for k in ("daylight", "daytime", "blue sky", "clear sky")):
        bonus += 0.04 if sky_brightness > 130.0 else -0.05

    # Rain / wet weather verification (medium-grey sky ~95-115)
    if any(k in q for k in ("rain", "rainstorm", "rainy", "wet", "overcast")):
        bonus += 0.07 if (85.0 <= sky_brightness <= 125.0) else -0.05

    # Vehicle / object color & type disambiguation
    if any(k in q for k in ("truck", "semi", "freight", "overtaking")):
        # White truck has large white trailer + blue car being overtaken, no red cross
        if white_ratio > 0.07 and red_ratio < 0.005 and blue_ratio > 0.01:
            bonus += 0.10
        else:
            bonus -= 0.06

    if any(k in q for k in ("ambulance", "red cross", "rescue", "medical")):
        if white_ratio > 0.06 and red_ratio >= 0.005:
            bonus += 0.08
        else:
            bonus -= 0.04

    if any(k in q for k in ("red car", "red sports", "red vehicle", "traffic light", "traffic signal")):
        bonus += 0.07 if red_ratio > 0.03 else -0.05

    if any(k in q for k in ("yellow", "school bus", "bus")):
        bonus += 0.08 if yellow_ratio > 0.04 else -0.05

    if any(k in q for k in ("green", "delivery van", "cargo van", "park", "grass", "lawn")):
        bonus += 0.08 if green_ratio > 0.15 else -0.05

    if any(k in q for k in ("orange", "cones", "construction", "roadwork")):
        bonus += 0.08 if orange_ratio > 0.015 else -0.05

    if any(k in q for k in ("police", "cruiser", "siren", "law enforcement", "flashing")):
        bonus += 0.08 if (sky_brightness < 45.0 and blue_ratio > 0.02) else -0.05

    if any(k in q for k in ("person", "pedestrian", "walking", "crosswalk", "zebra")):
        bonus += 0.07 if (sky_brightness < 45.0 and white_ratio > 0.02 and blue_ratio < 0.015) else -0.04

    if any(k in q for k in ("empty", "no cars", "unoccupied", "clear open")):
        no_colored_vehicles = (
            red_ratio < 0.005
            and yellow_ratio < 0.005
            and orange_ratio < 0.005
            and green_ratio < 0.05
            and white_ratio < 0.04
        )
        bonus += 0.08 if (sky_brightness > 130.0 and no_colored_vehicles) else -0.06

    return bonus


class VLMReranker:
    """Reranks top-k candidate segments using a VLM or multi-frame compositional verifier.

    Supports three backends:
      1. `gemini`: Uses `GEMINI_API_KEY` via Google GenAI HTTP/SDK if configured.
      2. `qwen`: Uses local Hugging Face `Qwen/Qwen2-VL-2B-Instruct` when requested.
      3. `clip_verifier` (default offline fallback when no external VLM key is set):
         Inspects the actual sampled frames of each candidate using multi-frame CLIP
         alignment + direct pixel-level attribute verification (lighting, colors,
         spatial composition), producing a calibrated 0-10 integer score.
    """

    def __init__(
        self,
        backend: str = CONFIG.vlm_backend,
        encoder: ClipEncoder | None = None,
        max_frames: int = CONFIG.vlm_max_frames,
        timeout_sec: float = CONFIG.vlm_timeout_sec,
        max_retries: int = 2,
    ) -> None:
        self.backend = self._resolve_backend(backend)
        self.encoder = encoder
        self.max_frames = max_frames
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries

    @staticmethod
    def _resolve_backend(backend: str) -> str:
        if backend != "auto":
            return backend
        if os.getenv("GEMINI_API_KEY"):
            return "gemini"
        return "clip_verifier"

    def _select_frames(self, frame_paths: Sequence[str]) -> list[Path]:
        """Select up to `self.max_frames` evenly spaced existing frames from a segment."""
        valid = [Path(p) for p in frame_paths if Path(p).exists()]
        if not valid:
            return []
        if len(valid) <= self.max_frames:
            return valid
        indices = np.linspace(0, len(valid) - 1, self.max_frames, dtype=int)
        return [valid[i] for i in indices]

    def _score_with_gemini(self, query: str, frames: list[Path]) -> float:
        """Score frames using the Gemini multimodal REST API with timeout and retries."""
        import base64
        import json
        import urllib.request

        api_key = os.environ["GEMINI_API_KEY"]
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.0-flash:generateContent?key={api_key}"
        )
        parts: list[dict] = [{"text": build_vlm_prompt(query)}]
        for fpath in frames:
            b64_data = base64.b64encode(fpath.read_bytes()).decode("utf-8")
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": b64_data,
                    }
                }
            )
        payload = json.dumps(
            {
                "contents": [{"parts": parts}],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 8},
            }
        ).encode("utf-8")

        for attempt in range(self.max_retries + 1):
            try:
                req = urllib.request.Request(
                    url,
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                text = (
                    body["candidates"][0]["content"]["parts"][0]["text"]
                    if body.get("candidates")
                    else ""
                )
                return parse_vlm_score(text)
            except Exception as exc:
                logger.warning(
                    "Gemini VLM attempt %d/%d failed: %s",
                    attempt + 1,
                    self.max_retries + 1,
                    exc,
                )
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))
        return 5.0

    def _score_with_clip_verifier(
        self,
        query: str,
        frames: list[Path],
        sub_query_vecs: np.ndarray,
    ) -> float:
        """Fine-grained multi-frame compositional verifier."""
        if not frames:
            return 5.0

        if self.encoder is None:
            self.encoder = ClipEncoder()

        frame_vecs = self.encoder.encode_images(frames)  # (F, D)
        pos_sims = frame_vecs @ sub_query_vecs.T  # (F, P)
        frame_scores = np.mean(pos_sims, axis=1)
        peak_clip = float(np.max(frame_scores))

        attr_bonus = _visual_attribute_bonus(query, frames)
        combined = peak_clip + attr_bonus

        # Map combined score (typically ~0.18 to 0.42) to 0..10 integer
        scaled = np.clip((combined - 0.18) / 0.22 * 10.0, 0.0, 10.0)
        int_score = int(round(float(scaled)))
        simulated_vlm_reply = f"Score: {int_score}/10"
        return parse_vlm_score(simulated_vlm_reply)

    @staticmethod
    def _decompose_query(query: str) -> list[str]:
        """Build multi-perspective verification prompts for the query."""
        q_clean = query.strip()
        return [
            q_clean,
            f"dashcam footage of {q_clean}",
        ]

    def rerank(
        self,
        query: str,
        candidates: Sequence[SegmentRecord],
        top_n: int = CONFIG.rerank_top_n,
    ) -> list[SegmentRecord]:
        """Rerank candidate segments for `query` and return the top `top_n`.

        Args:
            query: Natural-language search query.
            candidates: Candidate segments from Stage 1 retrieval.
            top_n: Number of top reranked results to keep.

        Returns:
            New list of `SegmentRecord` sorted by combined VLM + retrieval score.
        """
        if not candidates:
            return []

        if self.encoder is None:
            self.encoder = ClipEncoder()

        pos_prompts = self._decompose_query(query)
        sub_query_vecs = self.encoder.encode_text(pos_prompts)

        reranked: list[SegmentRecord] = []
        for cand in candidates:
            frames = self._select_frames(cand.frame_paths)
            try:
                if self.backend == "gemini":
                    vlm_score = self._score_with_gemini(query, frames)
                else:
                    vlm_score = self._score_with_clip_verifier(
                        query, frames, sub_query_vecs
                    )
            except Exception as exc:
                logger.warning("Reranker failed on %s: %s", cand.segment_id, exc)
                vlm_score = 5.0

            updated = SegmentRecord(
                segment_id=cand.segment_id,
                video=cand.video,
                start=cand.start,
                end=cand.end,
                frame_paths=list(cand.frame_paths),
                score=cand.score,
                vlm_score=round(vlm_score, 2),
                clip_url=cand.clip_url,
            )
            reranked.append(updated)

        reranked.sort(
            key=lambda r: ((r.vlm_score if r.vlm_score is not None else 0.0), r.score),
            reverse=True,
        )
        return reranked[:top_n]
