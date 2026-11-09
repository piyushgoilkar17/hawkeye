"""Stage 2 Vision-Language Model (VLM) Reranker (Phase 4)."""

from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from hawkeye.config import CONFIG
from hawkeye.embed.clip_encoder import ClipEncoder
from hawkeye.store.chroma_store import SegmentRecord

logger = logging.getLogger(__name__)

SCORE_REGEX = re.compile(r"\b(10|[0-9])\b")


def parse_vlm_score(response_text: str, fallback: float = 5.0) -> float:
    """Extract the first integer in [0, 10] from a VLM text response."""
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


class VLMReranker:
    """Reranks top-k candidate segments using a VLM or multi-frame compositional verifier."""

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
        frames: list[Path],
        sub_query_vecs: np.ndarray,
    ) -> float:
        """Multi-frame compositional verifier over real extracted video frames."""
        if not frames:
            return 5.0

        if self.encoder is None:
            self.encoder = ClipEncoder()

        frame_vecs = self.encoder.encode_images(frames)  # (F, D)
        pos_sims = frame_vecs @ sub_query_vecs.T  # (F, P)

        # Require alignment across decomposed clauses on the strongest frames
        min_clause = np.min(pos_sims, axis=1)
        mean_clause = np.mean(pos_sims, axis=1)
        frame_scores = 0.6 * min_clause + 0.4 * mean_clause

        sorted_scores = np.sort(frame_scores)[::-1]
        peak = float(sorted_scores[0])
        second = float(sorted_scores[1]) if len(sorted_scores) > 1 else peak
        combined = 0.75 * peak + 0.25 * second

        scaled = np.clip((combined - 0.16) / 0.16 * 10.0, 0.0, 10.0)
        int_score = int(round(float(scaled)))
        return parse_vlm_score(f"Score: {int_score}/10")

    @staticmethod
    def _decompose_query(query: str) -> list[str]:
        """Decompose a natural-language query into verification clauses."""
        q_clean = query.strip()
        prompts = [
            q_clean,
            f"a video frame showing {q_clean}",
        ]
        for token in (" on ", " in ", " at ", " with ", " near ", " behind ", " across "):
            if token in q_clean.lower():
                parts = re.split(re.escape(token), q_clean, flags=re.IGNORECASE)
                for part in parts:
                    part = part.strip()
                    if len(part) >= 4:
                        prompts.append(f"a photo of {part}")
        return prompts

    def rerank(
        self,
        query: str,
        candidates: Sequence[SegmentRecord],
        top_n: int = CONFIG.rerank_top_n,
    ) -> list[SegmentRecord]:
        """Rerank candidate segments for `query` and return the top `top_n`."""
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
                    vlm_score = self._score_with_clip_verifier(frames, sub_query_vecs)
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
