"""
Podcast Dataset Factory — CLI Entry Point
=========================================
Usage:
    python main.py --file raw_audio/episode01.wav
    python main.py --file raw_audio/episode01.wav --force

Steps executed:
    1. Diarize the audio file and extract per-speaker embeddings (cached by SHA256).
    2. Resolve local speaker IDs to global cross-episode identities.
    3. Slice the audio into per-speaker clip files with metadata manifest.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from loguru import logger

# ── logger setup ──────────────────────────────────────────────────────
from src.config_loader import CFG

_LOG_DIR = Path(CFG["paths"]["logs"])
_LOG_DIR.mkdir(parents=True, exist_ok=True)
logger.remove()
logger.add(sys.stderr, level="INFO", colorize=True,
           format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}")
logger.add(_LOG_DIR / "pipeline_{time}.log", level="DEBUG", rotation="10 MB")

from src.diarization.diarizer import Diarizer
from src.resolver.resolver import Resolver
from src.slicer.slicer import Slicer


# ──────────────────────────────────────────────
# Pipeline
# ──────────────────────────────────────────────

def run_pipeline(audio_path: Path, force: bool = False) -> None:
    t0 = time.perf_counter()

    # ── Step 1: Diarization ───────────────────────────────────────────
    logger.info("═" * 60)
    logger.info(f"STEP 1 — Diarization: {audio_path.name}")
    logger.info("═" * 60)
    diarizer = Diarizer()
    result = diarizer.process(audio_path, force=force)

    speakers = {t.speaker_id for t in result.turns}
    logger.info(
        f"Found {len(result.turns)} segments across "
        f"{len(speakers)} speakers: {sorted(speakers)}"
    )

    # ── Step 2: Global Resolver ───────────────────────────────────────
    logger.info("═" * 60)
    logger.info("STEP 2 — Global Speaker Resolution")
    logger.info("═" * 60)
    resolver = Resolver()
    assignment = resolver.resolve(result)     # {local_id: global_id}
    label_map = {gid: resolver.label_for(gid) for gid in set(assignment.values())}

    logger.info("Assignment:")
    for local, gid in sorted(assignment.items()):
        guest_flag = " [GUEST]" if resolver.get_mapping().get(gid, {}).get("guest") else ""
        logger.info(f"  {local} → {gid} ({label_map[gid]}){guest_flag}")

    # ── Step 3: Slicing ───────────────────────────────────────────────
    logger.info("═" * 60)
    logger.info("STEP 3 — Audio Slicing")
    logger.info("═" * 60)
    slicer = Slicer()
    clips = slicer.slice(result, assignment, label_map)

    # ── Summary ───────────────────────────────────────────────────────
    elapsed = time.perf_counter() - t0
    logger.info("═" * 60)
    logger.info(f"DONE in {elapsed:.1f}s — {len(clips)} clips written")

    by_speaker: dict[str, int] = {}
    for c in clips:
        by_speaker[c.label] = by_speaker.get(c.label, 0) + 1

    for label, n in sorted(by_speaker.items()):
        mapping_entry = resolver.get_mapping()
        gid = next((g for g, e in mapping_entry.items() if e["label"] == label), label)
        guest_str = " (guest)" if mapping_entry.get(gid, {}).get("guest") else ""
        logger.info(f"  {label}{guest_str}: {n} clips")

    logger.info("═" * 60)
    logger.info(f"Review in the UI:  streamlit run src/ui/app.py")


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Podcast Dataset Factory — diarize, resolve, and slice a WAV file."
    )
    parser.add_argument(
        "--file", "-f",
        required=True,
        help="Path to the input .wav file (e.g. raw_audio/episode01.wav)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Ignore the embedding cache and re-process from scratch.",
    )
    args = parser.parse_args()

    audio_path = Path(args.file)
    if not audio_path.exists():
        logger.error(f"File not found: {audio_path}")
        sys.exit(1)

    run_pipeline(audio_path, force=args.force)


if __name__ == "__main__":
    main()
