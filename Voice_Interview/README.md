# Voice Interview

Whisper small로 면접 답변을 전사하고, 자소서·공고에서 관련 근거를 검색해 로컬 Qwen 4B로 질문을 만든다. MeloTTS 또는 Windows 한국어 음성으로 질문을 재생한다. MuJoCo에 연결하면 듣기·처리·말하기 상태를 머리와 안테나 모션으로 보여준다.

| 위치 | 역할 |
| --- | --- |
| `src/reachy_interview/` | 면접 UI, STT, RAG, TTS 워커, 시뮬레이터 연결 |
| `config/default.json` | STT·RAG 기준 설정 |
| `scripts/` | 모델 준비, 앱과 시뮬레이터 실행 |
| `tests/` | 설정 범위와 검색 청크의 원문 위치 확인 |

## 실행

Apple Silicon Mac의 통합 설치와 실행은 [루트 README의 macOS 안내](../README.md#macos-설치와-통합-시연)를 따른다.

이 폴더에서 PowerShell로 실행한다. Windows, Python 3.11, NVIDIA GPU를 기준으로 검증했다. CUDA PyTorch 설치 방법은 [PyTorch 설치 안내](https://pytorch.org/get-started/locally/)에서 드라이버에 맞게 선택한다.

```powershell
py -3.11 -m venv .venv
# .venv에 CUDA PyTorch를 설치한 후 아래 명령 실행
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\scripts\prepare_assets.ps1
.\scripts\run.ps1
```

로컬 llama.cpp는 기본으로 Vulkan 장치 `Vulkan0`을 쓴다. LLM만 CPU로 시험하려면 `run.ps1 -LlmCpu`를 붙인다. STT는 이 옵션과 별도로 Whisper GPU를 사용한다. 질문 생성이 처음 실행될 때 LLM과 RAG 모델을 불러온다. 기본 합성에는 Windows에 설치된 한국어 음성이나 준비된 MeloTTS 환경이 필요하다.

MeloTTS를 처음 준비할 때는 PowerShell 7에서 `./scripts/setup_melo.ps1`을 한 번 실행한다. 별도 환경에 설치하고 샘플 음성을 합성해 모델을 캐시에 저장한다. 이후 면접 앱에서는 모델을 한 번 불러와 질문마다 재사용한다.

MuJoCo를 사용하려면 `REACHY_SIM_DAEMON`에 SDK의 `reachy-mini-daemon.exe` 경로를 설정한 후 `run.ps1 -Simulation`을 실행한다. 이미 `127.0.0.1:8000`에서 실행 중인 MuJoCo를 재사용할 수 있다. 이 모션 어댑터는 데몬이 시뮬레이션이라고 응답할 때만 자세를 보낸다.

### macOS

Apple Silicon 맥에서는 같은 코드가 다음 차이로 동작한다(맥 실기기 검증 전, Linux에서 맥 분기만 시험함).

| 항목 | Windows | macOS |
| --- | --- | --- |
| 스크립트 | `scripts/*.ps1` | `scripts/*.sh`(같은 이름) |
| 가상환경 Python | `.venv\Scripts\python.exe` | `.venv/bin/python` |
| llama.cpp | `runtime/llama`의 Vulkan 빌드 | Homebrew `llama.cpp`(Metal, `PATH`의 `llama-server`) |
| Whisper | GPU(CUDA) | CPU(int8). CTranslate2에 맥 GPU 백엔드가 없다 |
| 기본 음성 | Windows 한국어 음성(`speak.ps1`) | macOS `say`의 한국어 음성(Yuna 우선) |
| MuJoCo 데몬 | `reachy-mini-daemon.exe` | `mjpython -m reachy_mini.daemon.app.main`(맥 MuJoCo 화면은 `mjpython`이 필요) |

```bash
brew install python@3.11 python-tk@3.11   # tkinter가 함께 있어야 한다(받아쓰기 모듈이 불러온다)
python3.11 -m venv .venv
.venv/bin/python -m pip install torch       # 맥은 일반 PyTorch(CUDA 없음)
.venv/bin/python -m pip install -r requirements.txt
scripts/prepare_assets.sh                   # Qwen GGUF, brew llama.cpp, e5, Whisper
scripts/run.sh                              # --simulation, --llm-cpu
```

- 한국어 음성이 없으면 시스템 설정 → 손쉬운 사용 → 읽기 및 말하기 → 시스템 음성 → 음성 관리에서 **Yuna**를 받는다. `say -v '?' | grep ko_KR`로 확인한다.
- MeloTTS는 선택이다: `scripts/setup_melo.sh`. 실패해도 macOS 음성으로 진행된다.
- 처음 마이크를 열 때 터미널의 마이크 권한을 묻는다. 거부했으면 시스템 설정 → 개인정보 보호 및 보안 → 마이크에서 켜고 터미널을 다시 연다.
- 시뮬레이터: reachy-mini를 설치한 환경의 `mjpython`이 `PATH`에 없으면 `REACHY_SIM_PYTHON`에 그 경로를 넣고 `scripts/start_sim.sh`.
- 검증 명령은 아래 PowerShell 명령과 같다. `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests`처럼 경로만 바꾼다.

### 기존 데모의 환경과 모델 재사용

```powershell
$env:REACHY_VOICE_HOME = (Resolve-Path '..\..\reachy_stt_test').Path
& "$env:REACHY_VOICE_HOME\.venv\Scripts\python.exe" -m pip install "langchain-text-splitters>=1,<2"
.\scripts\run.ps1 -Simulation
```

이미 사용하던 `.venv`, `.venv-tts`, `models`, `runtime`을 같은 경로에서 사용한다. Whisper 가중치는 실행 계정의 Hugging Face 캐시를 쓴다. 신규 환경에서 Qwen3-ASR도 비교하려면 `requirements-qwen-asr.txt`를 별도로 설치한다. 모델 가중치, 가상환경, 음성 파일, 개인 자소서는 Git에 넣지 않는다.

## 검증

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:PYTHONUTF8 = '1'
$voiceHome = if ($env:REACHY_VOICE_HOME) { $env:REACHY_VOICE_HOME } else { (Get-Location).Path }
& "$voiceHome\.venv\Scripts\python.exe" -m unittest discover -s tests
& "$voiceHome\.venv\Scripts\python.exe" -m reachy_interview.demo_check
& "$voiceHome\.venv\Scripts\python.exe" -m reachy_interview.compare_stt 'C:\path\answer.wav'
```

자동 면접은 첫 질문, 꼬리질문, 종료 멘트에 이어 답변 근거가 포함된 종합 피드백을 화면에 표시한다. 긴 답변은 앞뒤 발췌를 피드백에 사용한다. 답변 종료 이후의 STT 마무리, RAG 검색, LLM 호출(첫 로딩 포함), TTS 시간을 화면과 실행 터미널에서 확인할 수 있다.

### 실제 마이크와 시뮬레이터 검증

1. `run.ps1 -Simulation`으로 실행하고 K66과 MeloTTS를 선택한다. 샘플 자료를 넣고 실제 답변으로 5턴을 진행한다. 질문이 끝난 뒤 마이크가 열리고, 듣기·처리·말하기 상태에 맞춰 모션이 바뀌는지 본다.
2. 첫 답변과 다음 답변의 `답변 종료 → 출력 시작` 시간 및 단계별 시간을 기록한다. 5턴 끝에는 잘한 점과 보완할 점이 하나씩 나오고, 표시된 답변 번호와 발췌가 전사 내용에 맞는지 확인한다.
3. 새 면접에서 꼬리질문을 준비하는 중 한 번, 질문 음성이 재생되는 중 한 번 `자동 면접 종료`를 누른다. 이전 질문 소리가 멈추고, 재시작했을 때 첫 질문과 첫 턴으로 돌아오는지 확인한다.

### Whisper 거리·잡음 테스트

마이크에서 약 15~20cm 떨어져 평소 목소리로 말한다. 선풍기나 에어컨 바람이 마이크에 직접 닿지 않게 한다. 이 거리는 데스크 마이크 검증용 시작점이다.

같은 문장을 15·30·60cm에서 조용할 때와 팬을 켰을 때 녹음한다. 예문은 “배치 크기를 줄이지 않았습니다. Whisper로 전사했고 GPU 메모리 사용량은 15퍼센트 줄었습니다.”처럼 부정어, 숫자, 기술 용어가 들어간 문장을 쓴다.

위 검증 명령의 환경 변수를 설정한 뒤, 녹음 파일들을 한 번에 전달한다.

```powershell
& "$voiceHome\.venv\Scripts\python.exe" -m reachy_interview.compare_stt --vad 'C:\path\quiet-15cm.wav' 'C:\path\fan-60cm.wav'
```

파일마다 기준값(임계값 0.5, 앞뒤 여유 400ms), VAD 끄기, 약한 발화 보존(0.4, 600ms)의 전사문을 나란히 출력한다. VAD가 켜진 두 조건의 최소 무음 길이는 2초다. 부정어·숫자·기술 용어가 누락되거나 바뀌는지 원문과 대조한다. VAD를 껐을 때만 단어가 살아나면 발화 구간 감지에 따른 누락을 의심할 수 있다.
