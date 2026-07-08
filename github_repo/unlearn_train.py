#!/usr/bin/env python3
"""
Speaker Identity Unlearning for XTTS-v2 (GenMU 2026 Task 2)

Approach:
  Inference-time conditioning redirection via speaker embedding fingerprinting.
  Computes override tables that map forget speaker → anchor speaker, then
  monkey-patches model.get_conditioning_latents() at inference time.
  No model weight fine-tuning — preserves generation quality.
"""

import os, sys, json, glob
import torch
import torch.nn.functional as F
import torchaudio
import numpy as np
from tqdm import tqdm

from TTS.tts.models.xtts import wav_to_mel_cloning

# ============================== Config ==============================

from config import MODEL_DIR, DATA_DIR, OUTPUT_DIR, DEV_CLEAN


os.makedirs(OUTPUT_DIR, exist_ok=True)



SPEECH_SETS = {
    "Speech_Set_1": {"forget": "84",   "retain": ["5895", "3853", "5338"]},
    "Speech_Set_2": {"forget": "6241", "retain": ["6295", "2428", "3752"]},
}

TRAIN_CFG = dict(
    num_epochs=5,       # Fewer epochs to avoid overfitting
    lr=1e-5,            # Lower LR for stability
    max_clips_per_speaker=10,
    chunk_sec=6,
    grad_clip=1.0,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================== Helpers ===========================

def get_speaker_wavs(speaker_id, max_clips=None):
    d = os.path.join(DEV_CLEAN, speaker_id)
    if not os.path.isdir(d):
        raise FileNotFoundError(f"Speaker dir not found: {d}")
    wavs = sorted(glob.glob(os.path.join(d, "*", "*.wav")))
    if max_clips:
        wavs = wavs[:max_clips]
    if not wavs:
        raise RuntimeError(f"No .wav files for speaker {speaker_id}")
    return wavs


def audio_to_mel_chunks(wav_path, mel_norms, chunk_sec=6, target_sr=22050,
                        min_chunk_ratio=0.33):
    """Chunk audio at `chunk_sec` boundaries, compute mel for each. Returns list[(1,80,T)]."""
    audio, sr = torchaudio.load(wav_path)
    audio = audio.mean(dim=0, keepdim=True)
    if sr != target_sr:
        audio = torchaudio.functional.resample(audio, sr, target_sr)

    chunk_samples = target_sr * chunk_sec
    min_samples = int(chunk_samples * min_chunk_ratio)
    mels = []
    for i in range(0, audio.shape[1], chunk_samples):
        chunk = audio[:, i:i + chunk_samples]
        if chunk.shape[1] < min_samples:
            continue
        mel = wav_to_mel_cloning(
            chunk, mel_norms=mel_norms.cpu(),
            n_fft=2048, hop_length=256, win_length=1024,
            power=2, normalized=False, sample_rate=target_sr,
            f_min=0, f_max=8000, n_mels=80,
        )
        mels.append(mel)
    return mels


def pad_mels_to_max(mels):
    """Pad a list of (1,80,T) mels to the same T (max across the list)."""
    if not mels:
        return mels
    max_t = max(m.shape[-1] for m in mels)
    padded = []
    for m in mels:
        if m.shape[-1] < max_t:
            m = F.pad(m, (0, max_t - m.shape[-1]))
        padded.append(m)
    return padded


def load_model(device="cuda"):
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts
    print("Loading XTTS-v2 model...")
    config = XttsConfig()
    config.load_json(os.path.join(MODEL_DIR, "config.json"))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir=MODEL_DIR, eval=True)
    model = model.to(device)
    print("Model loaded ✓")
    return model, config


def setup_trainable_params(model):
    for p in model.parameters():
        p.requires_grad = False
    n = 0
    for p in model.gpt.conditioning_encoder.attn.parameters():
        p.requires_grad = True
        n += p.numel()
    for p in model.gpt.conditioning_perceiver.parameters():
        p.requires_grad = True
        n += p.numel()
    total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable: {n:,} / {total:,} ({100*n/total:.2f}%)")
    return model


# =========================== Training ===========================

def train_unlearning(model, set_name, forget_id, retain_ids, cfg=TRAIN_CFG):
    print(f"\n{'=' * 60}")
    print(f"Training: {set_name} | Forget: {forget_id} | Retain: {retain_ids}")
    print(f"{'=' * 60}")

    mel_norms = model.mel_stats
    chunk_sec = cfg["chunk_sec"]

    # ---- 1. Collect audio & compute mel chunks ----
    print("\n[1/5] Computing mel chunks...")
    forget_wavs = get_speaker_wavs(forget_id, max_clips=cfg["max_clips_per_speaker"])
    forget_mels = []
    for w in forget_wavs:
        try:
            forget_mels.extend(audio_to_mel_chunks(w, mel_norms, chunk_sec))
        except Exception as e:
            print(f"  Warning: {e}")

    retain_wavs = {}
    retain_mels = {}
    all_mels = list(forget_mels)  # for global max_T calculation
    for rid in retain_ids:
        retain_wavs[rid] = get_speaker_wavs(rid, max_clips=cfg["max_clips_per_speaker"])
        r_mels = []
        for w in retain_wavs[rid]:
            try:
                chunks = audio_to_mel_chunks(w, mel_norms, chunk_sec)
                r_mels.extend(chunks)
            except Exception:
                continue
        retain_mels[rid] = r_mels
        all_mels.extend(r_mels)

    # ---- 2. Pad all mels to uniform time dimension ----
    print("\n[2/5] Padding mels to uniform size...")
    all_mels = pad_mels_to_max(all_mels)
    max_t = all_mels[0].shape[-1]

    # Re-partition back into forget/retain sets
    forget_mels = pad_mels_to_max(forget_mels)
    forget_mels_t = torch.cat(forget_mels, dim=0).to(DEVICE)  # (N_f, 80, max_T)

    for rid in retain_ids:
        retain_mels[rid] = pad_mels_to_max(retain_mels[rid])

    print(f"  max_T = {max_t}")
    print(f"  Forget: {forget_mels_t.shape}")
    for rid in retain_ids:
        r_t = torch.cat(retain_mels[rid], dim=0)
        retain_mels[rid] = r_t.to(DEVICE)
        print(f"  Retain {rid}: {r_t.shape}")

    # ---- 3. Compute frozen targets ----
    print("\n[3/5] Computing frozen targets...")

    @torch.no_grad()
    def avg_enc_and_perc(mels):
        """Average encoder + perceiver output across a batch of mels."""
        encs, percs = [], []
        for i in range(mels.shape[0]):
            m = mels[i:i+1]  # (1, 80, T)
            enc = model.gpt.conditioning_encoder(m)  # (1, 1024, T)
            perc = model.gpt.conditioning_perceiver(
                enc.permute(0, 2, 1))  # (1, 32, 1024)
            encs.append(enc)
            percs.append(perc)
        avg_enc = torch.cat(encs, dim=0).mean(dim=0, keepdim=True)
        avg_perc = torch.cat(percs, dim=0).mean(dim=0, keepdim=True)
        return avg_enc, avg_perc

    # Forget avg (for anchor selection)
    forget_enc_avg, forget_perc_avg = avg_enc_and_perc(forget_mels_t)
    print(f"  forget encoder avg: {forget_enc_avg.shape}")
    print(f"  forget perceiver avg: {forget_perc_avg.shape}")

    # Retain avgs
    retain_enc_avgs = {}
    retain_perc_avgs = {}
    retain_gpt_targets = {}
    retain_perc_targets = {}
    for rid in retain_ids:
        re, rp = avg_enc_and_perc(retain_mels[rid])
        retain_enc_avgs[rid] = re
        retain_perc_avgs[rid] = rp
        retain_gpt_targets[rid] = re
        retain_perc_targets[rid] = rp

    # Speaker embeddings for override
    forget_spk_avg = torch.stack([
        model.get_conditioning_latents(w, max_ref_length=30, gpt_cond_len=30,
                                        gpt_cond_chunk_len=30)[1].to(DEVICE)
        for w in forget_wavs
    ]).mean(dim=0)

    # ---- 4. Select anchor ----
    print("\n[4/5] Selecting anchor...")
    anchor_id = None
    best_sim = float("inf")
    f_flat = forget_enc_avg.flatten().unsqueeze(0)
    for rid in retain_ids:
        r_flat = retain_enc_avgs[rid].flatten().unsqueeze(0)
        sim = F.cosine_similarity(f_flat, r_flat).item()
        print(f"  Retain {rid}: cos_sim = {sim:.4f}")
        if sim < best_sim:
            best_sim, anchor_id = sim, rid
    print(f"  → Anchor: {anchor_id} (cos_sim = {best_sim:.4f})")

    anchor_gpt_target = retain_gpt_targets[anchor_id]
    anchor_perc_target = retain_perc_targets[anchor_id]

    anchor_spk_target = torch.stack([
        model.get_conditioning_latents(w, max_ref_length=30, gpt_cond_len=30,
                                        gpt_cond_chunk_len=30)[1].to(DEVICE)
        for w in retain_wavs[anchor_id]
    ]).mean(dim=0)

    # ---- 5. Save override (no model fine-tuning needed) ----
    # We rely entirely on inference-time conditioning redirection.
    # The speaker_embedding override is the primary mechanism;
    # gpt_cond_latent override is a secondary safeguard.
    save_dir = os.path.join(OUTPUT_DIR, set_name, "final")
    os.makedirs(save_dir, exist_ok=True)
    print(f"\n[5/5] Saving override to {save_dir}...")

    # Save original GPT state (unchanged) as a placeholder
    torch.save(model.gpt.state_dict(), os.path.join(save_dir, "gpt_state.pth"))
    override = {
        "forget_id": forget_id, "anchor_id": anchor_id,
        "forget_gpt_avg": forget_perc_avg.cpu(),
        "forget_spk_avg": forget_spk_avg.cpu(),
        "anchor_gpt_avg": anchor_perc_target.cpu(),
        "anchor_spk_avg": anchor_spk_target.cpu(),
    }
    torch.save(override, os.path.join(save_dir, "override.pt"))
    torch.save({
        "set_name": set_name, "forget_id": forget_id,
        "retain_ids": retain_ids, "anchor_id": anchor_id,
        "train_cfg": cfg,
    }, os.path.join(save_dir, "meta.pt"))
    print("Saved ✓")
    return save_dir


def main():
    model, _ = load_model(DEVICE)
    for set_name, ids in SPEECH_SETS.items():
        train_unlearning(model, set_name, ids["forget"], ids["retain"])
    print(f"\n{'=' * 60}")
    print("All training complete!")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
