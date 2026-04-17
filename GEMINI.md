# GEMINI.md

This file provides foundational mandates and contextual guidance for Gemini CLI when working in the OmniVoice repository.

## Project Overview

**OmniVoice** is an omnilingual zero-shot text-to-speech (TTS) model supporting 600+ languages. It is built on a **Diffusion Language Model** architecture, achieving high-quality speech synthesis with a real-time factor (RTF) of ~0.025 (~40x real-time).

### Core Features
- **Voice Cloning**: Replicate a voice using 3–10 seconds of reference audio.
- **Voice Design**: Generate speech based on descriptive instructions (e.g., "male, young adult, high pitch, British accent").
- **Auto Voice**: Generate speech without specific voice conditioning.
- **Long Audio Support**: Handles 30s+ audio via sentence-boundary chunking and cross-fading.

### Technology Stack
- **Frameworks**: PyTorch, HuggingFace Transformers, Accelerate.
- **Audio Tokenizer**: HiggsAudioV2 (8 codebook layers, 1025 tokens/layer).
- **Data Loading**: WebDataset (tar shards) for scalable training.
- **Interface**: Gradio for web-based demos.

---

## Building and Running

### Installation
The project uses `uv` for dependency management.
```bash
uv sync                  # Standard installation
uv sync --extra eval     # Include evaluation tools (ASR, WER, etc.)
```

### Inference Commands
```bash
# Web UI (Gradio)
PYTHONPATH=. uv run python omnivoice/cli/demo.py --model k2-fsa/OmniVoice --device cuda --share

# CLI Single Inference
omnivoice-infer --text "Hello world" --ref_audio voice.wav --output out.wav
omnivoice-infer --text "Hello world" --instruct "male, British accent" --output out.wav

# Batch Inference (Multi-GPU)
omnivoice-infer-batch --test_list test.jsonl --res_dir results/
```

### Training Commands
Training is performed using HuggingFace Accelerate and DeepSpeed.
```bash
# Distributed Training
accelerate launch --num_processes 4 -m omnivoice.cli.train \
    --train_config examples/config/train_config_finetune.json \
    --data_config examples/config/data_config_finetune.json \
    --output_dir exp/finetune
```

---

## Development Conventions

### Audio & Tokens
- **Sample Rate**: 24,000 Hz (24 kHz) is mandatory for all audio processing.
- **Audio Format**: Float32 tensors of shape `(channels, time)`, channels-first.
- **Tokenization**: Multi-layer audio tokens are used. `token_id[layer] = raw_id + layer * 1025`.

### Text & Metadata
- **Language IDs**: Use ISO 639-3 codes (e.g., `"en"`, `"zh"`, `"ko"`, `"ja"`).
- **Voice Design**: `instruct` strings are comma-separated attributes (gender, age, pitch, accent, style).
- **Manifests**: Training and evaluation use JSONL manifests or WebDataset `.tar` shards.

### Core Modules
- **`omnivoice/models/omnivoice.py`**: The primary `PreTrainedModel` class and `generate()` logic.
- **`omnivoice/training/trainer.py`**: The `OmniTrainer` class handling the training loop.
- **`omnivoice/utils/`**: Utility functions for audio (`audio.py`), text (`text.py`), and duration estimation (`duration.py`).

### Performance Tips
- For TITAN Xp (Pascal) GPUs, use CUDA 11.8 (configured in `pyproject.toml`).
- Use `fp16` or `bf16` for inference to maximize throughput.
- Set `PYTHONPATH=.` when running scripts from the root directory.
- **Critical**: Always run server-like processes (e.g., `demo.py`) using `is_background: true` to prevent blocking the agent's execution loop.
