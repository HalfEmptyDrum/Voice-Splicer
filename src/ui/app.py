"""
Streamlit Dashboard — Podcast Dataset Factory
=============================================
Run with:
    streamlit run src/ui/app.py

Tabs
────
1. Library Overview  — table of all global speakers; rename + guest status
2. Speaker Review    — listen to clips, approve/reject per clip
3. Export            — copy approved clips into labeled export folders
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import streamlit as st

# ── ensure project root is on sys.path ────────────────────────────────
_ROOT = Path(__file__).parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config_loader import CFG
from src.resolver.resolver import Resolver
from src.slicer.slicer import ClipRecord, Slicer

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Podcast Dataset Factory",
    page_icon="🎙️",
    layout="wide",
)

# ──────────────────────────────────────────────
# Cached resource loaders
# ──────────────────────────────────────────────

@st.cache_resource
def get_resolver() -> Resolver:
    return Resolver()


@st.cache_resource
def get_slicer() -> Slicer:
    return Slicer()


def load_all_clips() -> list[ClipRecord]:
    slicer = get_slicer()
    clips: list[ClipRecord] = []
    for manifest in Slicer.all_manifests():
        clips.extend(slicer._load_manifest(manifest))
    return clips


def manifest_for(episode: str) -> Path:
    return Path(CFG["paths"]["metadata"]) / f"{episode}_manifest.json"


# ──────────────────────────────────────────────
# Sidebar — pipeline trigger
# ──────────────────────────────────────────────

def sidebar() -> None:
    with st.sidebar:
        st.title("🎙️ Dataset Factory")
        st.markdown("---")

        raw_dir = Path(CFG["paths"]["raw_audio"])
        wav_files = sorted(raw_dir.glob("*.wav"))

        st.subheader("Run Pipeline")
        if not wav_files:
            st.info(f"Drop `.wav` files into `{raw_dir.name}/` to get started.")
        else:
            selected = st.selectbox(
                "Audio file",
                options=[f.name for f in wav_files],
            )
            force = st.checkbox("Force re-process (ignore cache)", value=False)
            if st.button("▶ Run Pipeline", type="primary"):
                cmd = [
                    sys.executable, str(_ROOT / "main.py"),
                    "--file", str(raw_dir / selected),
                ]
                if force:
                    cmd.append("--force")
                with st.spinner("Running pipeline …"):
                    result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode == 0:
                    st.success("Pipeline finished!")
                    st.cache_resource.clear()
                    st.rerun()
                else:
                    st.error("Pipeline failed!")
                    st.code(result.stderr, language="text")

        st.markdown("---")
        st.caption(f"Segments: `{CFG['paths']['processed_segments']}`")
        st.caption(f"Exports:  `{CFG['paths']['exports']}`")


# ──────────────────────────────────────────────
# Tab 1 — Library Overview
# ──────────────────────────────────────────────

def tab_library(resolver: Resolver, clips: list[ClipRecord]) -> None:
    st.header("Speaker Library")

    mapping = resolver.get_mapping()
    if not mapping:
        st.info("No speakers found yet. Run the pipeline on a `.wav` file first.")
        return

    # Build summary table data
    clip_counts: dict[str, int] = {}
    for c in clips:
        clip_counts[c.global_id] = clip_counts.get(c.global_id, 0) + 1

    for gid, entry in mapping.items():
        with st.expander(
            f"{'👤' if not entry['guest'] else '🎤'} **{entry['label']}** "
            f"({gid}) — {clip_counts.get(gid, 0)} clips, "
            f"{entry['episode_count']} episode(s)"
            + (" · *Guest*" if entry["guest"] else ""),
            expanded=False,
        ):
            col_a, col_b, col_c = st.columns([3, 2, 1])
            with col_a:
                new_label = st.text_input(
                    "Rename to",
                    value=entry["label"],
                    key=f"rename_{gid}",
                )
            with col_b:
                st.markdown(f"**Episodes:** {', '.join(entry['episodes'])}")
            with col_c:
                if st.button("Save", key=f"save_{gid}"):
                    resolver.rename(gid, new_label)
                    st.success(f"Renamed → {new_label}")
                    st.cache_resource.clear()
                    st.rerun()


# ──────────────────────────────────────────────
# Tab 2 — Speaker Review
# ──────────────────────────────────────────────

def tab_review(resolver: Resolver, clips: list[ClipRecord]) -> None:
    st.header("Clip Review")

    mapping = resolver.get_mapping()
    if not mapping:
        st.info("Run the pipeline first.")
        return

    global_ids = list(mapping.keys())
    labels = [mapping[g]["label"] for g in global_ids]
    sel_label = st.selectbox("Select speaker", labels)
    sel_gid = global_ids[labels.index(sel_label)]

    speaker_clips = [c for c in clips if c.global_id == sel_gid]
    if not speaker_clips:
        st.warning("No clips found for this speaker.")
        return

    # Sort by duration descending, show top N
    n = CFG["ui"]["preview_clips_per_speaker"]
    top_clips = sorted(speaker_clips, key=lambda c: -c.duration)
    min_ui_dur = CFG["ui"]["ui_min_duration"]
    top_clips = [c for c in top_clips if c.duration >= min_ui_dur][:n]

    st.markdown(f"Showing top **{len(top_clips)}** clips (by duration) for `{sel_label}`")

    slicer = get_slicer()

    for clip in top_clips:
        clip_path = Path(clip.file_path)
        if not clip_path.exists():
            st.warning(f"Missing: {clip_path.name}")
            continue

        col_audio, col_meta, col_actions = st.columns([4, 3, 2])
        with col_audio:
            with open(clip_path, "rb") as f:
                st.audio(f.read(), format="audio/wav")
        with col_meta:
            st.caption(
                f"Episode: `{clip.episode}`  \n"
                f"Start: `{clip.start:.2f}s`  End: `{clip.end:.2f}s`  \n"
                f"Duration: `{clip.duration:.2f}s`"
            )
        with col_actions:
            approved = st.checkbox(
                "Approved",
                value=clip.approved,
                key=f"appr_{clip.file_path}",
            )
            if approved != clip.approved:
                slicer.update_approval(
                    manifest_for(clip.episode), clip.file_path, approved
                )
                st.rerun()


# ──────────────────────────────────────────────
# Tab 3 — Export
# ──────────────────────────────────────────────

def tab_export(resolver: Resolver, clips: list[ClipRecord]) -> None:
    st.header("Export")

    mapping = resolver.get_mapping()
    if not mapping:
        st.info("Nothing to export yet.")
        return

    export_root = Path(CFG["paths"]["exports"])

    st.markdown(
        "Select which speakers to export. Only **approved** clips will be copied."
    )

    selected_gids: list[str] = []
    for gid, entry in mapping.items():
        speaker_clips = [c for c in clips if c.global_id == gid and c.approved]
        checked = st.checkbox(
            f"**{entry['label']}** ({gid}) — {len(speaker_clips)} approved clips",
            value=not entry["guest"],
            key=f"export_{gid}",
        )
        if checked:
            selected_gids.append(gid)

    st.markdown("---")
    if st.button("📦 Export Selected", type="primary", disabled=not selected_gids):
        total = 0
        for gid in selected_gids:
            label = mapping[gid]["label"]
            dest_dir = export_root / label
            dest_dir.mkdir(parents=True, exist_ok=True)

            approved_clips = [c for c in clips if c.global_id == gid and c.approved]
            for clip in approved_clips:
                src = Path(clip.file_path)
                if src.exists():
                    shutil.copy2(src, dest_dir / src.name)
                    total += 1

        st.success(f"Exported **{total}** clips to `{export_root}/`")

        # Show a tree summary
        summary_lines = []
        for gid in selected_gids:
            label = mapping[gid]["label"]
            dest = export_root / label
            count = len(list(dest.glob("*.wav"))) if dest.exists() else 0
            summary_lines.append(f"  exports/{label}/  ({count} files)")
        st.code("\n".join(summary_lines))


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main() -> None:
    sidebar()

    resolver = get_resolver()
    clips = load_all_clips()

    tab1, tab2, tab3 = st.tabs(["📚 Library", "🎧 Review Clips", "📦 Export"])

    with tab1:
        tab_library(resolver, clips)
    with tab2:
        tab_review(resolver, clips)
    with tab3:
        tab_export(resolver, clips)


if __name__ == "__main__":
    main()
