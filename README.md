# OmniVoice 🌍 옴니보이스

<p align="center">
  <img width="200" height="200" alt="OmniVoice" src="https://zhu-han.github.io/omnivoice/pics/omnivoice.jpg" />
</p>

<p align="center">
  <a href="https://huggingface.co/k2-fsa/OmniVoice"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-FFD21E" alt="Hugging Face Model"></a>
  &nbsp;
  <a href="https://huggingface.co/spaces/k2-fsa/OmniVoice"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Space-blue" alt="Hugging Face Space"></a>
  &nbsp;
  <a href="https://arxiv.org/abs/2604.00688"><img src="https://img.shields.io/badge/arXiv-Paper-B31B1B.svg"></a>
  &nbsp;
  <a href="https://zhu-han.github.io/omnivoice"><img src="https://img.shields.io/badge/GitHub.io-Demo_Page-blue?logo=GitHub&style=flat-square"></a>
  &nbsp;
  <a href="https://colab.research.google.com/github/k2-fsa/OmniVoice/blob/master/docs/OmniVoice.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
</p>

**OmniVoice**는 600개 이상의 언어를 지원하는 혁신적인 다국어 제로샷 텍스트 음성 변환(TTS) 모델입니다. 새로운 확산 언어 모델(Diffusion Language Model) 아키텍처를 기반으로 고품질의 음성을 실시간보다 수십 배 빠르게 생성하며, 강력한 **보이스 클로닝**과 **목소리 디자인** 기능을 제공합니다.

---

### 📚 목차 (Contents)
- [✨ 주요 특징 (Key Features)](#-주요-특징-key-features)
- [⚙️ 설치 방법 (Installation)](#️-설치-방법-installation)
- [🚀 빠른 시작 (Quick Start)](#-빠른-시작-quick-start)
- [🐍 파이썬 API 사용법 (Python API)](#-파이썬-api-사용법-python-api)
- [🖥️ 명령행 도구 (CLI Tools)](#️-명령행-도구-cli-tools)
- [🧪 훈련 및 평가 (Training & Evaluation)](#-훈련-및-평가-training--evaluation)

---

## ✨ 주요 특징 (Key Features)

- **600개 이상의 언어 지원**: 현존하는 제로샷 TTS 모델 중 가장 방대한 언어 커버리지를 자랑합니다. ([전체 리스트 보기](docs/languages.md))
- **강력한 보이스 클로닝 (Voice Cloning)**: 단 3~10초의 목소리 샘플만으로도 대상의 음색과 감정을 똑같이 복제합니다.
- **자유로운 목소리 디자인 (Voice Design)**: 성별, 나이, 피치, 억양(한국어/영어/일본어 등), 속삭임 등 다양한 속성을 조합해 세상에 없던 목소리를 만들 수 있습니다.
- **정밀한 제어**: `[laughter]`(웃음), `[sigh]`(한숨) 같은 비언어적 표현 삽입 및 발음 교정 기능을 지원합니다.
- **압도적인 속도**: 실시간 대비 최대 40배 빠른 추론 속도(RTF 0.025)를 제공합니다.

---

## ⚙️ 설치 방법 (Installation)

가장 권장되는 방식인 **uv** 또는 일반적인 **pip**를 통해 설치할 수 있습니다.

### 1. uv 사용 (권장)
가장 빠르고 의존성 충돌 없는 설치 방식입니다.

```bash
git clone https://github.com/babaoflamp/OmniVoice.git
cd OmniVoice
uv sync
```

> **💡 TITAN Xp (Pascal GPU) 사용자 팁**:
> 구형 GPU를 사용 중이라면 `pyproject.toml`에서 CUDA 11.8 기반의 PyTorch(2.5.1)를 사용하도록 설정되어 있는지 확인하세요. 이 리포지토리는 이미 최적화되어 있습니다!

### 2. pip 사용
```bash
# 최신 소스코드에서 직접 설치
pip install git+https://github.com/babaoflamp/OmniVoice.git
```

---

## 🚀 빠른 시작 (Quick Start)

코딩 없이 바로 웹 브라우저에서 옴니보이스를 체험해 보세요!

### 한국어 지원 웹 데모 실행
본 리포지토리는 **한국어 인터페이스**가 적용된 웹 데모를 포함하고 있습니다.

```bash
PYTHONPATH=. uv run python omnivoice/cli/demo.py --model k2-fsa/OmniVoice --device cuda --share
```
- 실행 후 생성되는 `https://xxxx.gradio.live` 주소로 접속하세요.
- **보이스 클론** 탭에서 녹음 파일을 업로드해 보세요!

---

## 🐍 파이썬 API 사용법 (Python API)

### 🎙️ 보이스 클로닝 (Voice Cloning)
내 목소리나 연예인의 목소리를 복제해 보세요.

```python
from omnivoice import OmniVoice
import torch

# 모델 로드 (GPU 가속 활성화)
model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)

# 음성 생성
audio = model.generate(
    text="안녕하세요! 제 목소리를 똑같이 따라해 볼까요?",
    ref_audio="eunbi_sample.wav", # 참조할 목소리 파일
    ref_text="반갑습니다. 권은비입니다." # (선택) 참조 오디오의 실제 내용
)

import soundfile as sf
sf.write("cloned.wav", audio[0], 24000)
```

### 🎨 목소리 디자인 (Voice Design)
키워드만으로 원하는 목소리를 커스텀하세요.

```python
# 20대 청년의 활기찬 목소리 디자인
audio = model.generate(
    text="오늘 날씨가 정말 화창하네요! 산책 가기 딱 좋은 날이에요.",
    instruct="female, young adult, high pitch, korean accent"
)
```

---

## 🖥️ 명령행 도구 (CLI Tools)

| 명령어 | 설명 |
|---|---|
| `omnivoice-demo` | **한국어 지원** 웹 UI 데모 실행 |
| `omnivoice-infer` | 단일 문장 음성 합성 (클로닝/디자인) |
| `omnivoice-infer-batch` | 대규모 대량 합성 (멀티 GPU 지원) |

### 보이스 클로닝 예시
```bash
omnivoice-infer --text "안녕! 반가워." --ref_audio my_voice.wav --output hello.wav
```

---

## 🧪 훈련 및 평가 (Training & Evaluation)

자세한 데이터 준비 및 파인튜닝 가이드는 [examples/](examples/) 폴더를 참고해 주세요.

---

## 📄 라이선스 및 인용 (Citation)

이 프로젝트는 Apache-2.0 라이선스를 따릅니다.

```bibtex
@article{zhu2026omnivoice,
      title={OmniVoice: Towards Omnilingual Zero-Shot Text-to-Speech with Diffusion Language Models},
      author={Zhu, Han and Ye, Lingxuan and Kang, Wei and Yao, Zengwei and Guo, Liyong and Kuang, Fangjun and Han, Zhifeng and Zhuang, Weiji and Lin, Long and Povey, Daniel},
      journal={arXiv preprint arXiv:2604.00688},
      year={2026}
}
```
