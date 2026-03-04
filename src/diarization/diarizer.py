"""
Diarization Module
==================
Wraps pyannote/speaker-diarization-3.1 to produce per-file speaker turn
segments plus per-speaker average embeddings.

Results are cached to disk so re-running the pipeline never re-processes
a file that has not changed (cache key = SHA256 of the audio file).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from loguru import logger
from pyannote.audio import Audio, Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook
from pyannote.core import Annotation

from src.config_loader import CFG, get_hf_token


# ──────────────────────────────────────────────
# Data Structures
# ──────────────────────────────────────────────

@dataclass
class SpeakerTurn:
    speaker_id: str          # local ID, e.g. "SPEAKER_00"
    start: float             # seconds
    end: float               # seconds
    duration: float = field(init=False)

    def __post_init__(self):
        self.duration = round(self.end - self.start, 4)


@dataclass
class DiarizationResult:
    file_path: str
    file_hash: str
    turns: list[SpeakerTurn]
    # speaker_id -> flat numpy array (serialized as list for JSON)
    embeddings: dict[str, list[float]]
    processed_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["turns"] = [asdict(t) for t in self.turns]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "DiarizationResult":
        turns = [SpeakerTurn(**t) for t in d["turns"]]
        return cls(
            file_path=d["file_path"],
            file_hash=d["file_hash"],
            turns=turns,
            embeddings=d["embeddings"],
            processed_at=d.get("processed_at", 0.0),
        )


# ──────────────────────────────────────────────
# Cache helpers
# ──────────────────────────────────────────────

def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while buf := f.read(chunk):
            h.update(buf)
    return h.hexdigest()


def _cache_path(file_hash: str) -> Path:
    return Path(CFG["paths"]["embeddings_cache"]) / f"{file_hash}.json"


def _load_cache(file_hash: str) -> Optional[DiarizationResult]:
    p = _cache_path(file_hash)
    if p.exists():
        with open(p) as f:
            return DiarizationResult.from_dict(json.load(f))
    return None


def _save_cache(result: DiarizationResult) -> None:
    p = _cache_path(result.file_hash)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(result.to_dict(), f, indent=2)
    logger.debug(f"Cache saved → {p}")


# ──────────────────────────────────────────────
# Diarizer
# ──────────────────────────────────────────────

class Diarizer:
    """
    Lazy-loads the pyannote pipeline on first use and keeps it alive
    across multiple calls (singleton pattern per process).
    """

    _pipeline: Optional[Pipeline] = None
    _audio_io: Optional[Audio] = None

    def _ensure_loaded(self) -> None:
        if self._pipeline is not None:
            return
        logger.info("Loading pyannote diarization pipeline (first use) …")
        token = get_hf_token()
        self.__class__._pipeline = Pipeline.from_pretrained(
            CFG["diarization"]["model"],
            use_auth_token=token,
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.__class__._pipeline.to(torch.device(device))
        self.__class__._audio_io = Audio(sample_rate=16000, mono=True)
        logger.info(f"Pipeline loaded on {device}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, audio_path: str | Path, force: bool = False) -> DiarizationResult:
        """
        Run diarization + embedding extraction on *audio_path*.

        Args:
            audio_path: Path to a WAV (or any format pyannote supports).
            force:      If True, bypass the on-disk cache.

        Returns:
            DiarizationResult with speaker turns and average embeddings.
        """
        audio_path = Path(audio_path)
        assert audio_path.exists(), f"Audio file not found: {audio_path}"

        file_hash = _sha256(audio_path)
        if not force:
            cached = _load_cache(file_hash)
            if cached is not None:
                logger.info(f"Cache hit for {audio_path.name} ({file_hash[:8]}…)")
                return cached

        self._ensure_loaded()
        logger.info(f"Diarizing {audio_path.name} …")

        # ── Run pipeline ──────────────────────────────────────────────
        with ProgressHook() as hook:
            diarization: Annotation = self._pipeline(
                str(audio_path), hook=hook
            )

        # ── Extract turns ─────────────────────────────────────────────
        min_dur = CFG["diarization"]["min_segment_duration"]
        turns: list[SpeakerTurn] = []
        for segment, _, speaker in diarization.itertracks(yield_label=True):
            dur = segment.end - segment.start
            if dur < min_dur:
                continue
            turns.append(SpeakerTurn(
                speaker_id=speaker,
                start=round(segment.start, 4),
                end=round(segment.end, 4),
            ))

        logger.info(f"  → {len(turns)} segments across "
                    f"{len({t.speaker_id for t in turns})} speakers")

        # ── Compute per-speaker average embeddings ────────────────────
        embeddings = self._compute_embeddings(audio_path, turns)

        result = DiarizationResult(
            file_path=str(audio_path),
            file_hash=file_hash,
            turns=turns,
            embeddings={k: v.tolist() for k, v in embeddings.items()},
        )
        _save_cache(result)
        return result

    # ------------------------------------------------------------------
    # Embedding extraction
    # ------------------------------------------------------------------

    def _compute_embeddings(
        self,
        audio_path: Path,
        turns: list[SpeakerTurn],
    ) -> dict[str, np.ndarray]:
        """
        For each local speaker ID, sample up to N segments and return the
        L2-normalised mean embedding vector.
        """
        from pyannote.audio import Inference
        from pyannote.core import Segment

        token = get_hf_token()
        inference = Inference(
            CFG["embeddings"]["model"],
            window="whole",
            use_auth_token=token,
        )

        n_frames = CFG["embeddings"]["frames_per_speaker"]

        # Group turns by speaker
        by_speaker: dict[str, list[SpeakerTurn]] = {}
        for t in turns:
            by_speaker.setdefault(t.speaker_id, []).append(t)

        result: dict[str, np.ndarray] = {}
        for speaker, speaker_turns in by_speaker.items():
            # Sample longest segments first for best quality
            sampled = sorted(speaker_turns, key=lambda x: -x.duration)[:n_frames]
            vecs: list[np.ndarray] = []
            for turn in sampled:
                seg = Segment(turn.start, turn.end)
                emb = inference.crop(str(audio_path), seg)
                vecs.append(emb)

            avg = np.mean(vecs, axis=0)
            norm = np.linalg.norm(avg)
            result[speaker] = avg / norm if norm > 0 else avg
            logger.debug(f"  Embedding for {speaker}: dim={avg.shape[0]}")

        return result
