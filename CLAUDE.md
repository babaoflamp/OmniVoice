# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

OmniVoice is a multilingual zero-shot text-to-speech (TTS) model supporting 600+ languages. It supports three inference modes:
- **Voice Cloning**: Clone a target voice from 3–10 seconds of reference audio
- **Voice Design**: Generate speech from descriptive instructions (gender, age, pitch, accent, dialect, style)
- **Auto Voice**: Generate speech without voice conditioning

The core innovation is a Diffusion Language Model architecture that achieves ~40x real-time inference (RTF ~0.025).

## Commands

### Installation
```bash
uv sync                  # recommended
uv sync --extra eval     # include evaluation dependencies
```

### Inference
```bash
# Single inference
omnivoice-infer --text "Hello world" --ref_audio voice.wav --output out.wav
omnivoice-infer --text "Hello world" --instruct "male, British accent" --output out.wav

# Batch inference (multi-GPU)
omnivoice-infer-batch --test_list test.jsonl --res_dir results/

# Web demo
PYTHONPATH=. uv run python omnivoice/cli/demo.py --model k2-fsa/OmniVoice --device cuda --share
```

### Training
```bash
# Full training pipeline (verify → tokenize → train)
bash examples/run_emilia.sh

# Fine-tuning from pretrained checkpoint
bash examples/run_finetune.sh

# Distributed training directly
accelerate launch --num_processes 4 -m omnivoice.cli.train \
    --train_config config.json --data_config data.json --output_dir exp/
```

### Evaluation
```bash
bash examples/run_eval.sh
```

There is no test suite or linter configured.

## Architecture

### Inference Pipeline

**Entry: `omnivoice/cli/infer.py`** → **Core model: `omnivoice/models/omnivoice.py`**

`OmniVoice` (a HuggingFace `PreTrainedModel`) wraps:
- `text_tokenizer`: HuggingFace AutoTokenizer for input text
- `audio_tokenizer`: HiggsAudioV2 — encodes/decodes audio ↔ discrete tokens (8 codebook layers, vocab size 1025)
- `llm`: LLM backbone (e.g., Qwen3-0.6B)
- `audio_embeddings`: Embedding layer for audio codebook tokens
- `audio_heads`: Linear layers predicting audio tokens per codebook layer

**Generation flow** (`OmniVoice.generate()`):
1. Normalize input (language detection, duration estimation)
2. Build prompt with style tokens (`<|denoise|>`, `<|lang_start|>`, `<|instruct_start|>`, `<|text_start|>`, etc.)
3. Iterative diffusion-style decoding (default 32 steps) — unmask tokens progressively across codebook layers
4. For long audio (>30s threshold): chunk at sentence boundaries, generate each chunk, cross-fade results
5. Post-process: silence removal, fade in/out, volume normalization

**Key generation hyperparameters** (in `OmniVoiceGenerationConfig`):
- `num_step` (32): decoding iterations
- `guidance_scale` (2.0): classifier-free guidance strength
- `t_shift` (0.1): time-step shift
- `layer_penalty_factor` (5.0): encourages early codebooks to unmask first
- `audio_chunk_duration` (15.0s): chunk size for long audio

### Training Pipeline

**Entry: `omnivoice/cli/train.py`** → **Trainer: `omnivoice/training/trainer.py`**

Data flows through three stages:
1. **`WebDatasetReader`** (`data/dataset.py`): streams audio/text pairs from WebDataset tar shards
2. **`OmniVoiceSampleProcessor`** (`data/processor.py`): tokenizes text, encodes audio, applies random masking — loss is computed only on masked tokens in the generation region
3. **`PackingIterableDataset`** + **`PackingDataCollator`** (`data/batching.py`, `data/collator.py`): packs variable-length samples into fixed token budgets (default 8192 tokens/batch)

`OmniTrainer` uses HuggingFace Accelerate for distributed training (supports DeepSpeed). Loss is cross-entropy per codebook layer with codebook weights `[8, 8, 6, 6, 4, 4, 2, 2]` (earlier layers weighted higher).

Training configs live in `examples/config/`:
- `train_config_emilia.json`: from-scratch (300k steps, LR 1e-4)
- `train_config_finetune.json`: fine-tuning (5k steps, LR 5e-5)

### Utilities

| File | Purpose |
|------|---------|
| `utils/audio.py` | Load (wav/flac/ogg/mp3/m4a), resample to 24 kHz, silence removal, chunking |
| `utils/voice_design.py` | Valid attribute constants (gender, age, pitch, accent, dialect, style) + EN/ZH mapping |
| `utils/text.py` | Chunking at punctuation boundaries (abbreviation-aware) |
| `utils/duration.py` | Rule-based duration estimation |
| `utils/lang_map.py` | 600+ language code/name mappings |

## Key Conventions

- **Audio shape**: always `(channels, time)` float32, channels-first
- **Sample rate**: 24 kHz throughout the pipeline
- **Audio token IDs**: multi-layer, shifted — `token_id[layer] = raw_id + layer * 1025`
- **Language IDs**: ISO 639-3 codes (`"en"`, `"zh"`, `"ja"`, etc.)
- **Instruct format**: comma-separated attributes, e.g. `"male, young, low pitch, British accent"`
- **JSONL manifest format**: `{"id": "...", "audio_path": "...", "text": "...", "language_id": "en", "instruct": "..."}`
- **Logging**: TensorBoard via tensorboardX
