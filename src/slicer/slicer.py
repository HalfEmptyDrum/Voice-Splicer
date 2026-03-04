"""
Audio Slicer & Extraction Module
=================================
Cuts a raw audio file into per-speaker clips based on diarization turns
and the resolved global identities. Applies gentle fades and resamples to
the configured target sample rate.

Output layout
─────────────
processed_segments/
  Global_00/
    episode01_001234.wav   # filename: <stem>_<start_ms_zero_padded>.wav
    episode01_045678.wav
  Global_01/
    ...

metadata/
  episode01_manifest.json  # full clip index for this episode
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from loguru import logger
from pydub import AudioSegment
from tqdm import tqdm

from src.config_loader import CFG
from src.diarization.diarizer import DiarizationResult, SpeakerTurn


# ──────────────────────────────────────────────
# Data Structures
# ──────────────────────────────────────────────

@dataclass
class ClipRecord:
    global_id: str
    local_id: str
    label: str          # friendly name at time of slicing (may be Global_XX)
    episode: str
    start: float        # seconds
    end: float          # seconds
    duration: float
    file_path: str      # absolute path to the .wav clip
    approved: bool = True   # user can flip this in the UI


# ──────────────────────────────────────────────
# Slicer
# ──────────────────────────────────────────────

class Slicer:

    def __init__(self) -> None:
        self._seg_root = Path(CFG["paths"]["processed_segments"])
        self._meta_root = Path(CFG["paths"]["metadata"])
        self._min_dur: float = CFG["diarization"]["min_segment_duration"]
        self._max_dur: float = CFG["diarization"]["max_segment_duration"]
        self._fade_ms: int = CFG["audio"]["fade_ms"]
        self._sample_rate: int = CFG["audio"]["sample_rate"]
        self._fmt: str = CFG["audio"]["export_format"]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def slice(
        self,
        result: DiarizationResult,
        assignment: dict[str, str],       # local_id → global_id
        label_map: dict[str, str],        # global_id → friendly label
    ) -> list[ClipRecord]:
        """
        Cut *result.file_path* into per-speaker clips.

        Args:
            result:     DiarizationResult from the Diarizer.
            assignment: Mapping of local → global speaker IDs from the Resolver.
            label_map:  Mapping of global_id → friendly label for folder naming.

        Returns:
            List of ClipRecord describing every written clip.
        """
        audio_path = Path(result.file_path)
        episode = audio_path.stem

        # Check for existing manifest (skip already-processed episodes)
        manifest_path = self._meta_root / f"{episode}_manifest.json"
        if manifest_path.exists():
            logger.info(f"Manifest exists for {episode}, loading from cache.")
            return self._load_manifest(manifest_path)

        logger.info(f"Slicing {audio_path.name} into clips …")
        raw_audio = AudioSegment.from_file(str(audio_path))

        records: list[ClipRecord] = []
        for turn in tqdm(result.turns, desc="Slicing", unit="seg"):
            global_id = assignment.get(turn.speaker_id)
            if global_id is None:
                continue

            sub_records = self._process_turn(
                raw_audio, turn, global_id,
                label_map.get(global_id, global_id), episode,
            )
            records.extend(sub_records)

        self._save_manifest(manifest_path, records)
        logger.info(f"Slicing complete: {len(records)} clips written.")
        return records

    # ------------------------------------------------------------------
    # Turn processing (handles long segments via splitting)
    # ------------------------------------------------------------------

    def _process_turn(
        self,
        audio: AudioSegment,
        turn: SpeakerTurn,
        global_id: str,
        label: str,
        episode: str,
    ) -> list[ClipRecord]:
        if turn.duration < self._min_dur:
            return []

        out_dir = self._seg_root / global_id
        out_dir.mkdir(parents=True, exist_ok=True)

        # Split overly long segments into max_dur chunks
        if turn.duration > self._max_dur:
            return self._split_turn(audio, turn, global_id, label, episode, out_dir)

        clip = self._extract_clip(audio, turn.start, turn.end)
        out_path = out_dir / f"{episode}_{int(turn.start * 1000):010d}.{self._fmt}"
        clip.export(str(out_path), format=self._fmt,
                    parameters=["-ar", str(self._sample_rate)])

        return [ClipRecord(
            global_id=global_id,
            local_id=turn.speaker_id,
            label=label,
            episode=episode,
            start=turn.start,
            end=turn.end,
            duration=turn.duration,
            file_path=str(out_path),
        )]

    def _split_turn(
        self,
        audio: AudioSegment,
        turn: SpeakerTurn,
        global_id: str,
        label: str,
        episode: str,
        out_dir: Path,
    ) -> list[ClipRecord]:
        records: list[ClipRecord] = []
        n_chunks = math.ceil(turn.duration / self._max_dur)
        chunk_dur = turn.duration / n_chunks

        for i in range(n_chunks):
            start = turn.start + i * chunk_dur
            end = min(turn.start + (i + 1) * chunk_dur, turn.end)
            dur = end - start
            if dur < self._min_dur:
                continue
            clip = self._extract_clip(audio, start, end)
            out_path = out_dir / f"{episode}_{int(start * 1000):010d}.{self._fmt}"
            clip.export(str(out_path), format=self._fmt,
                        parameters=["-ar", str(self._sample_rate)])
            records.append(ClipRecord(
                global_id=global_id,
                local_id=turn.speaker_id,
                label=label,
                episode=episode,
                start=round(start, 4),
                end=round(end, 4),
                duration=round(dur, 4),
                file_path=str(out_path),
            ))
        return records

    def _extract_clip(self, audio: AudioSegment, start: float, end: float) -> AudioSegment:
        clip = audio[int(start * 1000):int(end * 1000)]
        clip = clip.set_frame_rate(self._sample_rate).set_channels(1)
        clip = clip.fade_in(self._fade_ms).fade_out(self._fade_ms)
        return clip

    # ------------------------------------------------------------------
    # Manifest helpers
    # ------------------------------------------------------------------

    def _save_manifest(self, path: Path, records: list[ClipRecord]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump([asdict(r) for r in records], f, indent=2)
        logger.debug(f"Manifest saved → {path}")

    def _load_manifest(self, path: Path) -> list[ClipRecord]:
        with open(path) as f:
            data = json.load(f)
        return [ClipRecord(**d) for d in data]

    # ------------------------------------------------------------------
    # UI helpers
    # ------------------------------------------------------------------

    def update_approval(self, manifest_path: str | Path, clip_path: str, approved: bool) -> None:
        """Toggle the approved flag for a single clip and re-save manifest."""
        path = Path(manifest_path)
        records = self._load_manifest(path)
        for r in records:
            if r.file_path == str(clip_path):
                r.approved = approved
                break
        self._save_manifest(path, records)

    @staticmethod
    def all_manifests() -> list[Path]:
        meta = Path(CFG["paths"]["metadata"])
        return sorted(meta.glob("*_manifest.json"))
