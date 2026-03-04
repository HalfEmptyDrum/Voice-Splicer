"""
Global Speaker Resolver
=======================
Maps local per-episode speaker IDs (e.g. "SPEAKER_00") to stable cross-episode
global identities (e.g. "Global_00") using cosine similarity against a
persisted centroid library.

speaker_mapping.json schema
───────────────────────────
{
  "Global_00": {
    "label":         "Host_A",          # user-assigned friendly name (default = global_id)
    "centroid":      [...],             # L2-normalised average embedding (float list)
    "episode_count": 3,                 # number of distinct episodes this speaker appeared in
    "episodes":      ["ep01", "ep02"],  # episode stems
    "guest":         false              # true when episode_count < recurring_min_episodes
  },
  ...
}
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger

from src.config_loader import CFG
from src.diarization.diarizer import DiarizationResult


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def _next_global_id(mapping: dict) -> str:
    idx = len(mapping)
    return f"Global_{idx:02d}"


# ──────────────────────────────────────────────
# Resolver
# ──────────────────────────────────────────────

class Resolver:
    """
    Loads / updates the global speaker_mapping.json.
    Thread-safety: single-process only (file lock not implemented).
    """

    def __init__(self) -> None:
        self._path = Path(CFG["paths"]["speaker_mapping"])
        self._threshold: float = CFG["resolver"]["match_threshold"]
        self._guest_threshold: int = CFG["resolver"]["recurring_min_episodes"]
        self._mapping: dict = self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> dict:
        if self._path.exists():
            with open(self._path) as f:
                return json.load(f)
        return {}

    def save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "w") as f:
            json.dump(self._mapping, f, indent=2)
        logger.debug(f"speaker_mapping saved → {self._path}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def resolve(self, result: DiarizationResult) -> dict[str, str]:
        """
        Assign each local speaker ID in *result* to a global identity.

        Returns
        -------
        dict[local_speaker_id, global_id]
            e.g. {"SPEAKER_00": "Global_00", "SPEAKER_01": "Global_02"}
        """
        episode_stem = Path(result.file_path).stem
        assignment: dict[str, str] = {}

        for local_id, emb_list in result.embeddings.items():
            emb = np.array(emb_list, dtype=np.float32)
            global_id = self._match_or_create(emb, episode_stem)
            assignment[local_id] = global_id
            logger.info(f"  {local_id} → {global_id}")

        # Refresh guest flags across all global speakers
        self._refresh_guest_flags()
        self.save()
        return assignment

    # ------------------------------------------------------------------
    # Internal logic
    # ------------------------------------------------------------------

    def _match_or_create(self, emb: np.ndarray, episode_stem: str) -> str:
        best_id: Optional[str] = None
        best_sim = -1.0

        for gid, entry in self._mapping.items():
            centroid = np.array(entry["centroid"], dtype=np.float32)
            sim = _cosine_sim(emb, centroid)
            if sim > best_sim:
                best_sim = sim
                best_id = gid

        if best_id is not None and best_sim >= self._threshold:
            # Update centroid with running mean
            entry = self._mapping[best_id]
            n = entry["episode_count"]
            old_centroid = np.array(entry["centroid"], dtype=np.float32)
            new_centroid = (old_centroid * n + emb) / (n + 1)
            norm = np.linalg.norm(new_centroid)
            entry["centroid"] = (new_centroid / norm if norm > 0 else new_centroid).tolist()

            if episode_stem not in entry["episodes"]:
                entry["episodes"].append(episode_stem)
                entry["episode_count"] = len(entry["episodes"])

            logger.debug(f"Matched {best_id} (sim={best_sim:.3f})")
            return best_id

        # No match — create new global identity
        new_id = _next_global_id(self._mapping)
        norm = np.linalg.norm(emb)
        centroid = (emb / norm if norm > 0 else emb).tolist()
        self._mapping[new_id] = {
            "label": new_id,          # default label = global ID
            "centroid": centroid,
            "episode_count": 1,
            "episodes": [episode_stem],
            "guest": False,
        }
        logger.info(f"New global speaker created: {new_id}")
        return new_id

    def _refresh_guest_flags(self) -> None:
        for entry in self._mapping.values():
            entry["guest"] = entry["episode_count"] < self._guest_threshold

    # ------------------------------------------------------------------
    # UI helpers (called by Streamlit)
    # ------------------------------------------------------------------

    def rename(self, global_id: str, new_label: str) -> None:
        """Assign a friendly name to a global speaker and persist."""
        if global_id not in self._mapping:
            raise KeyError(f"Unknown global speaker: {global_id}")
        self._mapping[global_id]["label"] = new_label.strip()
        self.save()

    def get_mapping(self) -> dict:
        """Return a fresh copy of the full mapping dict."""
        self._mapping = self._load()
        return dict(self._mapping)

    def label_for(self, global_id: str) -> str:
        return self._mapping.get(global_id, {}).get("label", global_id)
