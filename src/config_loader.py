"""Loads config.yaml and exposes a typed singleton."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()

_ROOT = Path(__file__).parent.parent
_CONFIG_PATH = _ROOT / "config.yaml"


def _load() -> dict[str, Any]:
    with open(_CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    # Resolve relative paths to absolute from project root
    for key, rel in cfg["paths"].items():
        cfg["paths"][key] = str(_ROOT / rel)
    return cfg


CFG: dict[str, Any] = _load()


def get_hf_token() -> str:
    token = os.getenv(CFG["diarization"]["hf_token_env"], "")
    if not token:
        raise EnvironmentError(
            f"HuggingFace token not found. Set {CFG['diarization']['hf_token_env']} "
            "in your .env file or environment."
        )
    return token
