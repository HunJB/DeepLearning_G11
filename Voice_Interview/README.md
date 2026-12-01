# Voice Interview

Whisper small로 면접 답변을 전사하고, 자소서·공고에서 관련 근거를 검색해 로컬 Qwen 4B로 질문을 만든다. MeloTTS 또는 Windows 한국어 음성으로 질문을 재생한다. MuJoCo에 연결하면 듣기·처리·말하기 상태를 머리와 안테나 모션으로 보여준다.

| 위치 | 역할 |
| --- | --- |
| `src/reachy_interview/` | 면접 UI, STT, RAG, TTS 워커, 시뮬레이터 연결 |
| `config/default.json` | STT·RAG 기준 설정 |
| `scripts/` | 모델 준비, 앱과 시뮬레이터 실행 |
| `tests/` | 설정 범위와 검색 청크의 원문 위치 확인 |

## 실행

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

자동 면접은 첫 질문, 꼬리질문, 종료 멘트까지 연결한다. 실제 마이크 발화, 종료 후 종합 피드백, 비전 모듈과의 상태 통합은 팀 통합 단계에서 검증한다.

### Whisper 거리·잡음 테스트

마이크에서 약 15~20cm 떨어져 평소 목소리로 말한다. 선풍기나 에어컨 바람이 마이크에 직접 닿지 않게 한다. 이 거리는 데스크 마이크 검증용 시작점이다.

같은 문장을 15·30·60cm에서 조용할 때와 팬을 켰을 때 녹음한다. 예문은 “배치 크기를 줄이지 않았습니다. Whisper로 전사했고 GPU 메모리 사용량은 15퍼센트 줄었습니다.”처럼 부정어, 숫자, 기술 용어가 들어간 문장을 쓴다.

위 검증 명령의 환경 변수를 설정한 뒤, 녹음 파일들을 한 번에 전달한다.

```powershell
& "$voiceHome\.venv\Scripts\python.exe" -m reachy_interview.compare_stt --vad 'C:\path\quiet-15cm.wav' 'C:\path\fan-60cm.wav'
```

파일마다 기준값(임계값 0.5, 앞뒤 여유 400ms), VAD 끄기, 약한 발화 보존(0.4, 600ms)의 전사문을 나란히 출력한다. VAD가 켜진 두 조건의 최소 무음 길이는 2초다. 부정어·숫자·기술 용어가 누락되거나 바뀌는지 원문과 대조한다. VAD를 껐을 때만 단어가 살아나면 발화 구간 감지에 따른 누락을 의심할 수 있다.
