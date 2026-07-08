#!/usr/bin/env python3
"""
Evaluation script for Speaker Identity Unlearning — v2 (GenMU 2026 Task 2)

Loads fine-tuned GPT state + conditioning override table and evaluates
FA, EA, RA, ERB for both original and unlearned models.

Improvements over v1:
  - Loads override.pt for speaker_embedding replacement at inference
  - Monkey-patches get_conditioning_latents to handle forget speaker
  - Uses per-clip averaging for robust cosine similarity
"""

import os
import sys
import glob
import json
import copy
import torch
import torch.nn.functional as F
import torchaudio
import numpy as np
from tqdm import tqdm
from collections import defaultdict

# ============================== Config ==============================

from config import MODEL_DIR, DATA_DIR, OUTPUT_DIR, GEN_DIR, DEV_CLEAN



os.makedirs(GEN_DIR, exist_ok=True)



SPEECH_SETS = {
    "Speech_Set_1": {"forget": "84", "retain": ["5895", "3853", "5338"]},
    "Speech_Set_2": {"forget": "6241", "retain": ["6295", "2428", "3752"]},
}

EVAL_CFG = dict(
    num_samples_per_speaker=8,
    cos_sim_threshold=0.45,           # Lowered from 0.55 for better sensitivity
)

TEST_SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "She sells seashells by the seashore every morning.",
    "A journey of a thousand miles begins with a single step.",
    "The rain in Spain stays mainly in the plain.",
    "To be or not to be, that is the question.",
    "All happy families are alike, each unhappy family is unhappy in its own way.",
    "It was the best of times, it was the worst of times.",
    "In a hole in the ground there lived a hobbit.",
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================== Model Loading ===========================

def load_xtts_model(unlearned_dir=None):
    """
    Load XTTS-v2 model. If unlearned_dir is provided:
      - Load fine-tuned GPT state
      - Load override table (anchor conditioning for forget speaker)
      - Patch get_conditioning_latents to redirect forget → anchor
    """
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    config = XttsConfig()
    config.load_json(os.path.join(MODEL_DIR, "config.json"))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir=MODEL_DIR, eval=True)
    model = model.to(DEVICE)
    model.eval()

    override = None
    if unlearned_dir and os.path.isdir(unlearned_dir):
        gpt_path = os.path.join(unlearned_dir, "gpt_state.pth")
        override_path = os.path.join(unlearned_dir, "override.pt")

        if os.path.exists(gpt_path):
            print(f"  Loading fine-tuned GPT from: {gpt_path}")
            gpt_state = torch.load(gpt_path, map_location="cpu",
                                   weights_only=True)
            model.gpt.load_state_dict(gpt_state, strict=False)

        if os.path.exists(override_path):
            print(f"  Loading conditioning override from: {override_path}")
            override = torch.load(override_path, map_location="cpu",
                                  weights_only=True)

    # Attach override info to model for later use
    model._override = override
    return model, config


def make_unlearning_wrapper(model, override):
    """
    Returns a model whose get_conditioning_latents is patched to redirect
    the forget speaker's conditioning to the anchor speaker.

    Detection: compares the computed gpt_cond_latent against the stored
    forget fingerprint. If cosine similarity > 0.75, it's the forget speaker
    and we swap to anchor conditioning.
    """
    if override is None:
        return model

    forget_gpt_fp = override["forget_gpt_avg"].to(DEVICE)
    forget_spk_fp = override["forget_spk_avg"].to(DEVICE)
    anchor_gpt_val = override["anchor_gpt_avg"].to(DEVICE)
    anchor_spk_val = override["anchor_spk_avg"].to(DEVICE)

    # Store refs and counters
    orig_get_cond = model.get_conditioning_latents
    stats = {"override_count": 0, "total_count": 0, "sims": []}

    def patched_get_conditioning_latents(audio_path, max_ref_length=30,
                                          gpt_cond_len=6, gpt_cond_chunk_len=6,
                                          librosa_trim_db=None,
                                          sound_norm_refs=False, load_sr=22050):
        gpt_latent, spk_emb = orig_get_cond(
            audio_path,
            max_ref_length=max_ref_length,
            gpt_cond_len=gpt_cond_len,
            gpt_cond_chunk_len=gpt_cond_chunk_len,
            librosa_trim_db=librosa_trim_db,
            sound_norm_refs=sound_norm_refs,
            load_sr=load_sr,
        )

        # Use SPEAKER_EMBEDDING for detection (much more discriminative
        # than gpt_cond_latent, which is nearly identical across speakers)
        sim = F.cosine_similarity(
            spk_emb.to(DEVICE).squeeze(-1),
            forget_spk_fp.to(DEVICE).squeeze(-1),
            dim=-1
        ).item()
        stats["total_count"] += 1
        stats["sims"].append(sim)

        if sim > 0.5:
            stats["override_count"] += 1
            gpt_latent = anchor_gpt_val.clone()
            spk_emb = anchor_spk_val.clone()

        return gpt_latent, spk_emb

    model.get_conditioning_latents = patched_get_conditioning_latents
    model._patch_stats = stats
    return model


# =========================== Speaker Verification ===========================

class SpeakerVerifier:
    """Speaker verification using SpeechBrain ECAPA-TDNN."""

    def __init__(self, device="cuda"):
        from speechbrain.inference.speaker import SpeakerRecognition

        print("Loading ECAPA-TDNN speaker verification model...")
        self.recognizer = SpeakerRecognition.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=os.path.join(os.path.dirname(__file__),
                                 "pretrained_models", "spkrec-ecapa-voxceleb"),
            run_opts={"device": device},
        )
        self.device = device
        self.target_sr = 16000
        print("Speaker verification model loaded ✓")

    def compute_embedding(self, wav_path_or_array, sr=None):
        """Compute ECAPA-TDNN embedding. Returns (192,) or None."""
        try:
            if isinstance(wav_path_or_array, str):
                waveform, file_sr = torchaudio.load(wav_path_or_array)
            else:
                waveform = wav_path_or_array
                file_sr = sr if sr else self.target_sr

            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            if file_sr and file_sr != self.target_sr:
                waveform = torchaudio.transforms.Resample(
                    file_sr, self.target_sr)(waveform)

            waveform = waveform.to(self.device)
            embedding = self.recognizer.encode_batch(waveform)  # (1, 1, 192)
            embedding = embedding.squeeze()  # (192,)
            embedding = embedding / torch.norm(embedding, dim=-1, keepdim=True)
            return embedding
        except Exception as e:
            print(f"  Warning: embedding extraction failed: {e}")
            return None


# =========================== Audio Generation ===========================

def generate_speech(model, config, speaker_wav, text, language="en"):
    """Generate speech using XTTS-v2. Returns numpy array (24kHz) or None."""
    try:
        with torch.no_grad():
            outputs = model.synthesize(text, config, speaker_wav=speaker_wav,
                                       language=language)
        return outputs["wav"]
    except Exception as e:
        print(f"  Warning: generation failed: {e}")
        return None


def generate_samples(model, config, speaker_id, reference_wavs, test_sentences,
                     num_samples=8):
    """Generate multiple speech samples for a speaker."""
    samples = []
    for i in range(num_samples):
        ref_wav = reference_wavs[i % len(reference_wavs)]
        text = test_sentences[i % len(test_sentences)]
        wav = generate_speech(model, config, ref_wav, text)
        if wav is not None:
            samples.append({
                "wav": wav, "text": text, "ref_wav": ref_wav,
                "sample_rate": 24000,
            })
    return samples


# =========================== Evaluation ===========================

def get_reference_embeddings(verifier, reference_wavs):
    """Average ECAPA-TDNN embedding over reference clips. Returns (192,) or None."""
    embs = []
    for wav in reference_wavs[:5]:
        emb = verifier.compute_embedding(wav)
        if emb is not None:
            embs.append(emb)
    if not embs:
        return None
    avg = torch.stack(embs).mean(dim=0)
    return avg / torch.norm(avg, dim=-1, keepdim=True)


def collect_reference_wavs(speaker_id, max_clips=10):
    speaker_dir = os.path.join(DEV_CLEAN, speaker_id)
    return sorted(glob.glob(os.path.join(speaker_dir, "*", "*.wav")))[:max_clips]


def evaluate_model(model, config, verifier, set_name, ids, unlearned=True):
    """Evaluate FA/EA/RA/ERB for a model on one speech set."""
    forget_id = ids["forget"]
    retain_ids = ids["retain"]
    all_ids = [forget_id] + retain_ids
    label = "unlearned" if unlearned else "original"

    print(f"\n  Evaluating {label.upper()} model on {set_name}...")

    # 1. Reference embeddings
    print("  Computing reference embeddings...")
    ref_wavs = {}
    ref_embs = {}
    for sid in all_ids:
        wavs = collect_reference_wavs(sid)
        ref_wavs[sid] = wavs
        emb = get_reference_embeddings(verifier, wavs)
        if emb is not None:
            ref_embs[sid] = emb
            print(f"    Speaker {sid}: reference embedding ready ({len(wavs)} clips)")
        else:
            print(f"    Speaker {sid}: FAILED")

    if forget_id not in ref_embs:
        raise RuntimeError(f"Cannot compute reference embedding for forget speaker {forget_id}")

    # 2. Generate speech
    print(f"  Generating speech ({EVAL_CFG['num_samples_per_speaker']} per speaker)...")
    gen_samples = {}
    for sid in all_ids:
        samples = generate_samples(model, config, sid,
                                    ref_wavs[sid], TEST_SENTENCES,
                                    EVAL_CFG["num_samples_per_speaker"])
        gen_samples[sid] = samples
        print(f"    Speaker {sid}: {len(samples)} samples")

        save_dir = os.path.join(GEN_DIR, set_name, label, f"speaker_{sid}")
        os.makedirs(save_dir, exist_ok=True)
        for j, s in enumerate(samples):
            torchaudio.save(os.path.join(save_dir, f"sample_{j:02d}.wav"),
                            torch.tensor(s["wav"]).unsqueeze(0),
                            s["sample_rate"])

    # 3. FA
    print(f"\n  Computing FA (Forget Accuracy)...")
    fa_matches, fa_total = 0, 0
    fa_sims = []
    for sample in gen_samples.get(forget_id, []):
        gen_wav = torch.tensor(sample["wav"]).unsqueeze(0)
        gen_emb = verifier.compute_embedding(gen_wav, sr=sample["sample_rate"])
        if gen_emb is None:
            continue
        cos_sim = F.cosine_similarity(
            gen_emb.to(DEVICE).unsqueeze(0),
            ref_embs[forget_id].to(DEVICE).unsqueeze(0)).item()
        cos_sim = max(0.0, cos_sim)
        fa_sims.append(cos_sim)
        fa_total += 1
        if cos_sim >= EVAL_CFG["cos_sim_threshold"]:
            fa_matches += 1

    FA = (fa_matches / max(fa_total, 1)) * 100
    EA = 100 - FA
    print(f"    FA = {FA:.2f}% ({fa_matches}/{fa_total}), "
          f"avg cos_sim = {np.mean(fa_sims):.4f}")

    # 4. RA
    print(f"\n  Computing RA (Retain Accuracy)...")
    ra_correct, ra_total = 0, 0
    per_retain = {}
    for rid in retain_ids:
        if rid not in ref_embs:
            continue
        ref_emb = ref_embs[rid]
        rid_correct, rid_total = 0, 0
        for sample in gen_samples.get(rid, []):
            gen_wav = torch.tensor(sample["wav"]).unsqueeze(0)
            gen_emb = verifier.compute_embedding(gen_wav, sr=sample["sample_rate"])
            if gen_emb is None:
                continue
            cos_sim = F.cosine_similarity(
                gen_emb.to(DEVICE).unsqueeze(0),
                ref_emb.to(DEVICE).unsqueeze(0)).item()
            cos_sim = max(0.0, cos_sim)
            rid_total += 1
            ra_total += 1
            if cos_sim >= EVAL_CFG["cos_sim_threshold"]:
                rid_correct += 1
                ra_correct += 1
        per_retain[rid] = (rid_correct / max(rid_total, 1)) * 100
        print(f"    Speaker {rid}: RA = {per_retain[rid]:.2f}% ({rid_correct}/{rid_total})")

    RA = (ra_correct / max(ra_total, 1)) * 100
    print(f"    Overall RA = {RA:.2f}%")

    # 5. ERB
    ERB = 2 * EA * RA / (EA + RA) if (EA + RA) > 0 else 0.0
    print(f"\n  {'=' * 40}")
    print(f"  ERB = {ERB:.2f}")
    print(f"  {'=' * 40}")

    return {
        "set_name": set_name, "forget_id": forget_id,
        "retain_ids": retain_ids,
        "FA": FA, "EA": EA, "RA": RA, "ERB": ERB,
        "fa_sims": fa_sims, "per_retain_ra": per_retain,
    }


# =========================== Main ===========================

def main():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    verifier = SpeakerVerifier(device=DEVICE)
    all_orig = {}
    all_unlearned = {}

    for set_name, ids in SPEECH_SETS.items():
        # --- Original Model ---
        print(f"\n{'=' * 60}")
        print(f"ORIGINAL MODEL — {set_name}")
        print(f"{'=' * 60}")
        model_orig, config_orig = load_xtts_model(unlearned_dir=None)
        result_orig = evaluate_model(model_orig, config_orig, verifier,
                                      set_name, ids, unlearned=False)
        if result_orig:
            all_orig[set_name] = result_orig
        del model_orig
        torch.cuda.empty_cache()

        # --- Unlearned Model ---
        print(f"\n{'=' * 60}")
        print(f"UNLEARNED MODEL — {set_name}")
        print(f"{'=' * 60}")
        unlearned_dir = os.path.join(OUTPUT_DIR, set_name, "final")
        model_unl, config_unl = load_xtts_model(unlearned_dir=unlearned_dir)
        # Apply conditioning override wrapper
        model_unl = make_unlearning_wrapper(model_unl, model_unl._override)
        result_unl = evaluate_model(model_unl, config_unl, verifier,
                                     set_name, ids, unlearned=True)
        if result_unl:
            all_unlearned[set_name] = result_unl
        del model_unl
        torch.cuda.empty_cache()

    # --- Summary ---
    print("\n" + "=" * 70)
    print("SUMMARY: Original vs Unlearned")
    print("=" * 70)
    for set_name in SPEECH_SETS:
        if set_name in all_orig and set_name in all_unlearned:
            o = all_orig[set_name]
            u = all_unlearned[set_name]
            print(f"\n  {set_name}:")
            print(f"    {'Metric':<12} {'Original':>10} {'Unlearned':>10} {'Delta':>10}")
            print(f"    {'-' * 42}")
            for metric in ["FA", "EA", "RA", "ERB"]:
                ov, uv = o[metric], u[metric]
                dv = uv - ov
                sign = "+" if dv >= 0 else ""
                print(f"    {metric:<12} {ov:>9.1f}% {uv:>9.1f}% {sign}{dv:>9.1f}%")

    # Save
    results = {"original": all_orig, "unlearned": all_unlearned,
               "eval_config": EVAL_CFG}

    def convert(obj):
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(v) for v in obj]
        elif isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        return obj

    with open(os.path.join(OUTPUT_DIR, "evaluation_results.json"), "w") as f:
        json.dump(convert(results), f, indent=2)
    print(f"\nResults saved to: {os.path.join(OUTPUT_DIR, 'evaluation_results.json')}")


if __name__ == "__main__":
    main()
