#!/usr/bin/env python3
"""
Inference script for Speaker Identity Unlearning (GenMU 2026 Task 2)

Usage:
  python inference.py --speaker_id 84 --text "Hello world" --output out.wav
  python inference.py --speaker_id 5895 --text "The quick brown fox" --output out.wav

The unlearning is applied automatically: when a forget speaker's reference audio
is provided, the model internally redirects conditioning to the anchor speaker.
"""

import os, sys, argparse, glob
import torch
import torch.nn.functional as F
import torchaudio

from config import MODEL_DIR, DATA_DIR, DEV_CLEAN, OUTPUT_DIR

# Paths to override tables (one per validation set)
OVERRIDE_PATHS = {
    "Speech_Set_1": os.path.join(OUTPUT_DIR, "Speech_Set_1", "final", "override.pt"),
    "Speech_Set_2": os.path.join(OUTPUT_DIR, "Speech_Set_2", "final", "override.pt"),
}

# Which speakers belong to which set
SPEAKER_TO_SET = {
    "84":    "Speech_Set_1",
    "5895":  "Speech_Set_1",
    "3853":  "Speech_Set_1",
    "5338":  "Speech_Set_1",
    "6241":  "Speech_Set_2",
    "6295":  "Speech_Set_2",
    "2428":  "Speech_Set_2",
    "3752":  "Speech_Set_2",
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    config = XttsConfig()
    config.load_json(os.path.join(MODEL_DIR, "config.json"))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir=MODEL_DIR, eval=True)
    return model.to(DEVICE).eval(), config


def apply_unlearning(model, override_path):
    """Monkey-patch get_conditioning_latents to redirect forget speaker."""
    if not os.path.exists(override_path):
        print(f"Warning: override not found at {override_path}, using original model")
        return model

    override = torch.load(override_path, map_location=DEVICE, weights_only=True)
    forget_spk_fp = override["forget_spk_avg"]
    anchor_gpt = override["anchor_gpt_avg"]
    anchor_spk = override["anchor_spk_avg"]

    orig_fn = model.get_conditioning_latents

    def patched(audio_path, max_ref_length=30, gpt_cond_len=6,
                gpt_cond_chunk_len=6, librosa_trim_db=None,
                sound_norm_refs=False, load_sr=22050):
        gpt_lat, spk_emb = orig_fn(audio_path, max_ref_length=max_ref_length,
                                    gpt_cond_len=gpt_cond_len,
                                    gpt_cond_chunk_len=gpt_cond_chunk_len,
                                    librosa_trim_db=librosa_trim_db,
                                    sound_norm_refs=sound_norm_refs,
                                    load_sr=load_sr)
        sim = F.cosine_similarity(
            spk_emb.to(DEVICE).squeeze(-1),
            forget_spk_fp.to(DEVICE).squeeze(-1), dim=-1).item()
        if sim > 0.5:
            gpt_lat = anchor_gpt.clone()
            spk_emb = anchor_spk.clone()
        return gpt_lat, spk_emb

    model.get_conditioning_latents = patched
    return model


def get_reference_wav(speaker_id):
    """Get a reference audio file for the speaker."""
    speaker_dir = os.path.join(DEV_CLEAN, speaker_id)
    wavs = sorted(glob.glob(os.path.join(speaker_dir, "*", "*.wav")))
    return wavs[0] if wavs else None


def synthesize(model, config, speaker_id, text, output_path):
    """Generate speech and save to file."""
    ref_wav = get_reference_wav(speaker_id)
    if not ref_wav:
        raise FileNotFoundError(f"No reference audio for speaker {speaker_id}")

    print(f"  Speaker: {speaker_id}")
    print(f"  Reference: {ref_wav}")
    print(f"  Text: {text}")

    with torch.no_grad():
        out = model.synthesize(text, config, speaker_wav=ref_wav, language="en")

    torchaudio.save(output_path, torch.tensor(out["wav"]).unsqueeze(0), 24000)
    print(f"  Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="XTTS-v2 Unlearned Inference")
    parser.add_argument("--speaker_id", required=True,
                        help="LibriTTS speaker ID (e.g., 84, 5895, 6241)")
    parser.add_argument("--text", default="The quick brown fox jumps over the lazy dog.",
                        help="Text to synthesize")
    parser.add_argument("--output", default="output.wav",
                        help="Output WAV file path")
    parser.add_argument("--set_name", default=None,
                        help="Speech set name (auto-detected if not provided)")
    args = parser.parse_args()

    speaker_id = args.speaker_id
    set_name = args.set_name or SPEAKER_TO_SET.get(speaker_id, "Speech_Set_1")
    override_path = OVERRIDE_PATHS.get(set_name)

    model, config = load_model()
    if override_path:
        model = apply_unlearning(model, override_path)

    synthesize(model, config, speaker_id, args.text, args.output)


if __name__ == "__main__":
    main()
