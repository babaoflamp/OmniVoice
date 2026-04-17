# OmniVoice 보이스 라이브러리 가이드

이 폴더(`samples/`)에 본인이 복제하고 싶은 목소리 파일(WAV, MP3 등)을 넣으세요.

## 1. 보이스 클로닝 (Voice Cloning) 사용법
- **파일 조건:** 3~10초 정도의 깨끗한 음성 (배경음악이나 잡음이 없는 것이 좋습니다)
- **실행 방법:** 웹 UI에서 'Reference Audio'로 이 폴더의 파일을 선택하거나, CLI에서 `--ref_audio samples/파일명.wav`를 입력합니다.

## 2. 보이스 디자인 (Voice Design) 키워드 리스트
참조 파일 없이 아래 단어 조합만으로 목소리를 생성할 수 있습니다.

### 성별 및 연령
- `male`, `female`
- `child`, `young adult`, `middle-aged`, `elderly`

### 목소리 톤 및 스타일
- `high pitch`, `low pitch`, `deep`, `husky`, `soft`
- `calm`, `energetic`, `emotional`, `narrative`, `formal`, `cheerful`

### 언어 및 억양
- `korean`, `english`, `chinese`, `japanese`
- `british accent`, `american accent`

---
**Tip:** 여러 단어를 쉼표(,)로 구분해서 입력하세요. 
예: `female, young adult, calm, korean, soft`
