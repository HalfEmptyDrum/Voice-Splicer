# Podcast Dataset Factory

Turns a raw `.wav` podcast file into per-speaker folders of clean audio clips.
Resolves speaker identities across episodes and provides a browser UI for reviewing and labeling.

## How it works

```
raw_audio/*.wav
  → Diarize (pyannote-3.1)        who spoke when + speaker embeddings
  → Resolve (cosine similarity)   cross-episode global identities
  → Slice (pydub)                 per-speaker .wav clips + manifest
  → Streamlit UI                  rename, review, export
```

## Prerequisites

- Python 3.10+
- `ffmpeg` installed and on `PATH`
- A [HuggingFace](https://huggingface.co) account with access granted to:
  - [`pyannote/speaker-diarization-3.1`](https://huggingface.co/pyannote/speaker-diarization-3.1)
  - [`pyannote/wespeaker-voxceleb-resnet34-LM`](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM)

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Create your .env file and add your HuggingFace token
cp .env.example .env
# then open .env and set:  HF_TOKEN=hf_...
```

## Running the pipeline

```bash
python main.py --file raw_audio/episode01.wav
```

On first run this downloads the pyannote models (~1 GB). Subsequent runs on the
same file are instant thanks to the SHA256 embedding cache.

```bash
# Force re-processing (ignore cache)
python main.py --file raw_audio/episode01.wav --force
```

**What gets created:**

```
processed_segments/
  Global_00/episode01_0001234000.wav
  Global_01/episode01_0003456000.wav
  ...
metadata/
  embeddings_cache/<sha256>.json     ← diarization cache
  speaker_mapping/speaker_mapping.json
  episode01_manifest.json
```

## Reviewing and exporting in the UI

```bash
streamlit run src/ui/app.py
```

The dashboard has three tabs:

**Library** — see all detected speakers, their episode count, and whether they
are flagged as guests (appeared in fewer than 2 episodes). Type a friendly name
(e.g. `Host_A`) and click **Save** to rename a speaker globally.

**Review Clips** — select a speaker from the dropdown and listen to their top
clips in the browser. Uncheck **Approved** on any clip you want to exclude from
the export.

**Export** — tick the speakers you want to export and click **Export Selected**.
Approved clips are copied into `exports/<label>/`.

## Processing multiple episodes

Run the pipeline once per episode file. The resolver accumulates a shared
`speaker_mapping.json` across runs, so speakers who appear across multiple
episodes are automatically linked into the same global identity.

```bash
python main.py --file raw_audio/episode01.wav
python main.py --file raw_audio/episode02.wav
python main.py --file raw_audio/episode03.wav
```

## Configuration

All parameters live in [`config.yaml`](config.yaml). The most relevant ones:

| Parameter | Default | Description |
|---|---|---|
| `resolver.match_threshold` | `0.80` | Cosine similarity required to link a speaker to an existing identity |
| `resolver.recurring_min_episodes` | `2` | Episodes below this count are flagged as guests |
| `diarization.min_segment_duration` | `1.0s` | Clips shorter than this are discarded |
| `diarization.max_segment_duration` | `30.0s` | Longer segments are split into chunks |
| `audio.sample_rate` | `16000` | Output sample rate in Hz |
| `audio.fade_ms` | `20` | Fade-in/out applied to each clip |
| `ui.preview_clips_per_speaker` | `5` | Clips shown per speaker in the Review tab |

## Directory structure

```
raw_audio/           ← place input .wav files here
processed_segments/  ← auto-populated with per-speaker clips
metadata/
  embeddings_cache/  ← SHA256-keyed diarization cache (safe to delete to free space)
  speaker_mapping/   ← global speaker identity registry
exports/             ← final labeled clip folders after export
logs/                ← pipeline run logs
src/
  diarization/       ← pyannote wrapper + caching
  resolver/          ← cross-episode speaker identity logic
  slicer/            ← pydub audio slicing + manifest
  ui/                ← Streamlit dashboard
```
