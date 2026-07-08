"""Shared paths for GenMU 2026 Task 2. Change these to match your setup."""

import os

# --- Model & Data ---
# XTTS-v2 checkpoint directory (from HuggingFace: coqui/XTTS-v2)
MODEL_DIR = os.environ.get("XTTS_MODEL_DIR", "./XTTS-v2")

# LibriTTS dataset root (contains dev-clean/, train-clean-100/, etc.)
DATA_DIR = os.environ.get("LIBRITTS_DIR", "./LibriTTS")

# --- Output ---
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "./outputs")
GEN_DIR = os.environ.get("GEN_DIR", "./generated")

# --- LibriTTS dev-clean (evaluation speakers) ---
DEV_CLEAN = os.path.join(DATA_DIR, "dev-clean")
