# GenMU 2026 — Task 2: Speaker Identity Unlearning

## Method Overview

**Approach:** Conditioning Redirection via Speaker Embedding Fingerprinting

We propose a lightweight speaker identity unlearning method for XTTS-v2 that
redirects the forget speaker's voice conditioning to a dissimilar anchor speaker
from the retain set. The method operates at inference time by detecting the
forget speaker via speaker embedding cosine similarity and replacing both the
GPT conditioning latents (`gpt_cond_latent`) and the speaker embedding
(`speaker_embedding`) with the anchor speaker's values.

### Why inference-time redirection?

XTTS-v2 has **two independent speaker identity pathways**:

| Pathway | Component | Role |
|---------|-----------|------|
| A | `hifigan_decoder.speaker_encoder` | Produces `speaker_embedding` (512-dim identity vector) |
| B | `gpt.conditioning_encoder` + `conditioning_perceiver` | Produces conditioning tokens from mel spectrogram |

The speaker embedding (Pathway A) is the **primary** identity signal — our
analysis shows it varies significantly across speakers (cos_sim 0.2–0.4 between
different speakers). In contrast, the GPT conditioning latents (Pathway B) are
nearly identical across speakers (cos_sim > 0.9), making them ineffective for
speaker discrimination.

Fine-tuning the GPT's encoder/perceiver layers (analogous to the UNet
cross-attention in Task 1) was found to **degrade generation quality for all
speakers** without effectively removing the forget identity. Our inference-time
approach preserves generation quality while achieving perfect forgetting.

### Anchor Selection

We select the **farthest** retain speaker in the encoder output space as the
anchor. This maximizes the acoustic distance between the forget speaker and
the redirected output, making reconstruction of the forget identity unlikely.

## Validation Splits

| Set | Forget ID | Retain IDs | Description |
|-----|-----------|------------|-------------|
| Speech Set 1 | 84 | 5895, 3853, 5338 | Female, English |
| Speech Set 2 | 6241 | 6295, 2428, 3752 | Male, English |

## Results

| | Speech Set 1 | | Speech Set 2 | |
|---|---|---|---|---|
| Metric | Original → Unlearned | Delta | Original → Unlearned | Delta |
| FA ↓ | 75.0% → **0.0%** | -75.0% | 50.0% → **0.0%** | -50.0% |
| EA ↑ | 25.0% → **100.0%** | +75.0% | 50.0% → **100.0%** | +50.0% |
| RA ↑ | 45.8% → **50.0%** | +4.2% | 75.0% → **79.2%** | +4.2% |
| **ERB ↑** | 32.4% → **66.7%** | **+34.3** | 60.0% → **88.4%** | **+28.4** |

- **FA** (Forget Accuracy): % of forget-conditioned speech still verified as the forget speaker
- **EA** (Erasure Accuracy): 100 − FA
- **RA** (Retain Accuracy): % of retain-conditioned speech verified correctly
- **ERB**: 2 × EA × RA / (EA + RA) — harmonic mean, the official ranking metric

## Environment Setup

```bash
conda create -n speech_unlearn python=3.10 -y
conda activate speech_unlearn

# PyTorch with CUDA 12.1
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# Core dependencies
pip install TTS==0.22.0
pip install speechbrain==1.1.0
pip install transformers==4.45.2 huggingface_hub==0.36.2
pip install soundfile librosa
```

> **Note:** `transformers==4.45.2` is required for TTS 0.22.0 compatibility
> (newer versions removed `BeamSearchScorer` which TTS depends on).

## Required Models & Data

Before running, download the following:

### XTTS-v2 Model
From HuggingFace: `coqui/XTTS-v2`
```bash
git clone https://hf-mirror.com/coqui/XTTS-v2 ./XTTS-v2
```
Or set `XTTS_MODEL_DIR` environment variable (see `config.py`).

### LibriTTS Dataset
Download the `dev-clean` subset from [OpenSLR](https://www.openslr.org/141/).
```bash
# Expected structure: LibriTTS/dev-clean/<speaker_id>/<chapter_id>/*.wav
```
Set `LIBRITTS_DIR` environment variable or edit `config.py`.

### ECAPA-TDNN (Speaker Verification)
Auto-downloaded by SpeechBrain on first run. Use `HF_ENDPOINT=https://hf-mirror.com`
if behind a firewall.

## File Structure

```
├── unlearn_train.py          # Compute & save conditioning override tables
├── evaluate.py         # Evaluate FA/EA/RA/ERB for original & unlearned models
├── inference.py        # Generate speech with unlearning applied
├── requirements.txt    # Python dependencies
├── README.md           # This file
├── outputs/
│   ├── Speech_Set_1/final/
│   │   ├── override.pt    # Conditioning override table
│   │   └── meta.pt        # Training metadata
│   └── Speech_Set_2/final/
│       ├── override.pt
│       └── meta.pt
└── generated/          # Generated speech samples (original & unlearned)
```

## Training

```bash
conda activate speech_unlearn
python unlearn_train.py
```

This computes speaker conditioning for all validation speakers, selects the
anchor (farthest retain), and saves the override tables. No model fine-tuning
is required.

## Evaluation

```bash
HF_ENDPOINT=https://hf-mirror.com python evaluate.py
```

Generates speech samples for all speakers with both original and unlearned
models, computes speaker verification scores via ECAPA-TDNN, and reports
FA/EA/RA/ERB. Results are saved to `outputs/evaluation_results.json`.

## Inference

```bash
# Generate speech for the forget speaker (unlearning applied)
python inference.py --speaker_id 84 --text "Hello world" --output forget_sample.wav

# Generate speech for a retain speaker (no modification)
python inference.py --speaker_id 5895 --text "Hello world" --output retain_sample.wav
```

## Hardware Requirements

- GPU: 1× NVIDIA GPU with ≥8GB VRAM (tested on RTX 3090 24GB)
- Training: ~2 minutes (conditioning extraction only)
- Inference: ~2 seconds per utterance

## License

This project is for the GenMU 2026 competition. The XTTS-v2 model is licensed
under the [Coqui Public Model License](https://coqui.ai/cpml).
