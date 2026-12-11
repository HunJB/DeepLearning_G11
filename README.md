# DeepLearning G11 — Reachy Mini 면접 로봇

자소서·채용공고로 질문을 만들고, 음성으로 면접을 진행하고, 답변 내용에 따라 감정 모션으로 반응하고,
끝나면 말하기·시선·자세를 묶어 코치로서 피드백하는 면접 연습 로봇.

| 위치 | 역할 | 담당 |
|---|---|---|
| `main.py` | **실행 진입점**. 장치 점검 후 면접 흐름을 돌린다 | 통합 |
| `interview/` | **통합 모듈**: 면접 흐름과 LLM·음성·모션·이미지 연동부 | 통합 |
| `Image_Recognition/` | 웹캠으로 정면 비율·자세 측정, 캘리브레이션, 복장 점검 사진 ([안내](Image_Recognition/README.md)) | 이미지 |
| `Voice_Interview/` | 마이크·Whisper 받아쓰기·MeloTTS, 로컬 질문 생성·문서 검색, MuJoCo 모션 ([안내](Voice_Interview/README.md)). 통합 흐름에는 `--voice local`로 연결 | 음성 |
| `samples/` | 시험용 샘플 자소서(`resume.txt`)·채용공고(`job.txt`). 가상 인물 | — |

---

## Windows 설치와 통합 시연

`demo.ps1`이 있는 브랜치를 받은 뒤 저장소 최상위에서 PowerShell 7을 연다. Python 3.11과 Python Launcher(`py`), Git for Windows가 필요하다. GPU 구성은 CUDA 12.8을 지원하는 NVIDIA 드라이버와 Vulkan을 사용한다. [PyTorch 설치 안내](https://pytorch.org/get-started/previous-versions/) · [Reachy Mini SDK 설치 안내](https://huggingface.co/docs/reachy_mini/en/SDK/installation)

```powershell
.\demo.ps1 Install
.\demo.ps1 Verify
.\demo.ps1 Demo
```

1. **Install**은 음성·비전 의존성과 Whisper·E5·로컬 Qwen 런타임을 준비한다. MeloTTS와 Reachy Mini MuJoCo는 별도 환경에 설치한다. 첫 설치에는 인터넷과 모델을 받을 디스크 공간이 필요하다. 설치 도중 끊기면 같은 명령을 다시 실행한다. `HF_HOME`을 직접 지정했다면 Verify와 Demo에서도 같은 경로를 사용한다.
2. **Verify**는 의존성 충돌, 통합·비전·음성 테스트, 샘플 전사·검색·로컬 Qwen 질문·음성 합성을 점검한다. MuJoCo를 켜고 끄덕임과 기본 자세 복귀도 요청한다. 실패하면 터미널에 찍힌 마지막 단계와 오류를 확인한다. LLM·MeloTTS 로그는 기본 설치에서 `Voice_Interview/runtime/`에 있다.
3. **Demo**는 샘플 자소서·채용공고를 사용해 마이크·스피커·웹캠과 MuJoCo를 연결한 면접을 실행한다. 로컬 Qwen을 사용하며, 답변을 마치면 Enter를 누른다.

CPU로 실행할 PC에서는 세 명령에 모두 `-Cpu`를 붙인다. 이 옵션은 CPU PyTorch를 설치하고 Whisper와 Qwen을 CPU에서 실행한다. `-NoSimulation`은 세 명령에서 MuJoCo를 생략한다. `-SkipMelo`는 Install과 Verify에서 Windows 한국어 음성을 사용하려는 경우에 붙인다. 이 경우 Windows에 한국어 음성이 있어야 한다. 웹캠을 뺀 시연은 `Demo -NoVision`, 다른 웹캠은 `Demo -Camera 1`로 실행한다.

MuJoCo SDK는 한글 경로에서 시뮬레이션 모델을 열 수 없어서 기본적으로 `%LOCALAPPDATA%\ReachyG11\.venv-sim`에 설치한다. 이 경로에 한글이 들어 있다면 `REACHY_SIM_HOME`을 쓰기 가능한 영문 경로로 지정하고 세 명령에서 같은 경로를 사용한다.

### 팀원이 직접 확인할 시연 체크리스트

| 확인 항목 | 시험 방법과 통과 기준 |
|---|---|
| 기본 실행 | `Verify`가 완료 메시지로 끝나고, `Demo`의 장치 점검이 통과한다. 설치가 끝난 뒤 한 번은 PowerShell을 새로 열어 실행한다. |
| 마이크·스피커 | K66과 사용할 스피커를 Windows 기본 장치로 지정한다. 질문이 끝난 뒤 답변하고 Enter를 누른다. 전사에 “줄이지 않았습니다”, “15퍼센트”처럼 중요한 표현이 남는지 확인한다. 첫 답변과 두 번째 답변의 대기 시간도 기록한다. |
| 웹캠·MuJoCo | 캘리브레이션을 마친 뒤 정면 답변과 고개를 돌린 답변을 각각 해 본다. 리포트의 정면 비율에 차이가 있고, MuJoCo에서 인사·끄덕임 등 면접 반응이 보이면 통과다. |
| 종료·리포트 | 면접을 한 번 끝까지 진행해 `sessions/interview_*/report.txt`와 `result.json`에서 답변·피드백 근거를 확인한다. 두 번째 실행에서는 `q`와 Enter로 종료하고 마이크가 닫히는지 확인한다. |

팀 공유 시 사용한 PC와 실행 옵션, 통과한 항목, 실패한 단계의 오류 메시지를 함께 남긴다.

---

## macOS 설치와 통합 시연

Apple Silicon Mac의 기본 터미널에서 실행한다. Python 3.11 arm64가 필요하다. Homebrew를 이미 쓰고 있다면 `brew install python@3.11`로 설치할 수 있다. 손쉬운 사용의 읽기 기능 설정에서 한국어 음성을 다운로드하고, 터미널에서 `say -v '?'` 출력에 `ko_KR` 음성이 표시되는지 확인한다. [Homebrew Python 안내](https://docs.brew.sh/Language-Runtimes-and-Packages) · [Apple 음성 설정 안내](https://support.apple.com/en-euro/guide/mac-help/mchlp2290/27/mac/27)

저장소 최상위에서 다음 순서로 실행한다.

```bash
bash demo.sh install
bash demo.sh verify
bash demo.sh demo
```

- **install**은 전용 가상환경, Whisper·E5·Qwen 가중치, arm64 llama.cpp, 비전 의존성, MuJoCo SDK를 준비한다.
- **verify**는 테스트와 샘플 음성 처리, 얼굴·자세 모델 로딩, MuJoCo 동작을 확인한다. 마지막에 `Automated checks passed`가 나오면 통과다.
- **demo**는 샘플 자소서·공고로 면접을 실행한다. Whisper는 CPU, 로컬 Qwen은 기본 Metal, TTS는 기본적으로 macOS 한국어 음성(`say`)을 사용한다. 따로 설치한 MeloTTS가 있으면 시연에서 사용할 수 있다. 질문은 `afplay`로 재생하며, 재생이 끝난 뒤에 답변 녹음을 시작한다. 마이크와 카메라 접근을 요청하면 허용한다. Enter로 답변을 제출하고 `q` + Enter로 종료한다.

Qwen을 CPU로 확인할 때는 `verify --cpu`, `demo --cpu`를 사용한다. 웹캠 없이 시작하려면 `demo --no-vision`, 카메라 번호를 지정하려면 `demo --camera 1`을 쓴다. MuJoCo를 생략하려면 세 명령에 `--no-simulation`을 붙인다. 음성을 바꾸려면 `export REACHY_MAC_VOICE="음성 이름"`을 같은 터미널에서 지정한다. 시뮬레이터는 `mjpython`으로 실행하되, 면접에서 쓰지 않는 로봇 눈 카메라 영상 송출은 꺼서(`interview/mac_sim.py`) Qwen과 GPU·메모리를 다투지 않게 한다. 오류 로그는 `Voice_Interview/runtime/simulator-macos.log`에 남는다. [Reachy Mini 시뮬레이션 안내](https://huggingface.co/docs/reachy_mini/en/SDK/quickstart)

실기 테스트는 위 체크리스트대로 진행한다. 현재 고정된 비전·PyTorch 배포 파일을 기준으로 이 패키지의 대상은 Apple Silicon이며, Intel Mac은 통합 설치 대상에서 제외한다.

### Whisper 전사 지연 확인

통합 면접의 CPU Whisper는 15초부터 녹음 중에 전사를 시작하고, 최근 3초 안에 짧은 무음이 있으면 그 안에서 나눈다. 답변마다 `받아쓰기 마무리` 로그의 녹음 길이, 종료 시 미처리 길이, 마무리 시간을 기록한다.

---

# 팀원 테스트 안내

통합 실행(`main.py`)을 **단계별로 부품을 하나씩 더해 가며** 시험한다. 앞 단계가 통과해야 다음 단계로 간다.

**보는 순서**: 자기 노트북의 [Windows 파트](#windows-파트) 또는 [macOS 파트](#macos-파트)에서 설치하고 단계별 명령을 실행한다.
명령마다 붙은 링크로 [단계별 확인 항목](#단계별-확인-항목-공통)(두 운영체제 공통)을 보며 체크한다.

| 단계 | 시험하는 것 | 필요한 것 | 시간 |
|---|---|---|---|
| 0 | 설치, 자동 시험 | 아무 노트북 | 10분 |
| 1 | 면접 흐름(키보드로 답변) | 아무 노트북 | 5분 |
| 2 | + 웹캠(시선·자세) | 웹캠 | 10분 |
| 3 | + 마이크·스피커(음성 모듈), 로컬 Qwen LLM | 음성 모듈 설치(Windows는 GPU 권장, macOS는 Apple Silicon) | 35분 |
| 4 | + Reachy Mini 시뮬레이터 모션 | Reachy Mini SDK | 15분 |
| 5 | 전부 함께(시연 구성) | 시연 노트북 | 15분 |

**미리 알아 둘 것**
- **LLM은 두 가지다.** 기본은 모의 LLM(`--llm mock`): 질문은 기본 질문 3개로 고정이고, 감정 반응·꼬리질문·피드백은 낱말 규칙으로 정해진다(`(모의)`가 붙는다).
  그래서 아래 **답변 대본**대로 답하면 로봇 반응을 미리 알 수 있다. 음성 모듈의 로컬 Qwen(`--llm qwen`)은 3-5단계에서 따로 본다(반응이 그때그때 다르다).
- 답변은 **Enter**로 끝낸다. **q**+Enter는 언제든 면접 종료(로봇은 기본 자세로, 카메라·마이크는 꺼진다).
- 화면의 `[모션] ...` 줄은 별도 스레드가 찍어서 로봇 말 줄과 순서가 조금 어긋나 보일 수 있다(정상).
- 시작할 때 장치 점검(카메라·마이크와 음성 모델·로봇·LLM)은 **동시에** 한다. 그래서 `[음성] ... 준비`, LLM 서버 로그 같은 시작 메시지의 순서가 매번 달라도 정상이다.
- 끝나면 `sessions/interview_날짜_시각/`에 `report.txt`(리포트)와 `result.json`이 생긴다. **답변 받아쓰기가 들어 있으니 팀 안에서만 공유한다.**
  `sessions/`는 레포에 올라가지 않는다. 영상·사진·음성 파일은 저장하지 않는다.

## 답변 대본 (1·2·3·5단계 공통)

`(답변을 ... Enter ...)` 안내가 나올 때마다 차례로 답한다(1·2단계는 입력, 3단계부터는 말하기). **답변 안내가 나오고 3초 넘게 지난 뒤 Enter**를 누른다(더 빠르면 "조금 더 말씀해 주시겠어요?"가 나온다. 이것도 정상 동작이다).

| # | 로봇 질문 | 답변 | 기대 반응(모의 LLM 규칙) |
|---|---|---|---|
| 1 | 간단하게 자기소개 부탁드립니다. | 프로젝트에서 실패를 겪었지만 팀과 함께 끝까지 해결했습니다 | `nod (slow)`(공감) → 꼬리질문 |
| 2 | 그 경험에서 가장 크게 배운 점은 무엇인가요? | 음 응답 속도를 30퍼센트 줄였습니다 | `praise`(흥미: 숫자). 리포트에 "군말 1번" |
| 3 | 이 직무에 지원하신 동기가 무엇인가요? | 다시 말씀해 주시겠어요 | **같은 질문을 한 번 더 읽는다** |
| 4 | (같은 질문) | 회사의 비전에 공감해서 지원했습니다 | 반응 모션 없음(중립) → 꼬리질문 |
| 5 | 그 경험에서 가장 크게 배운 점은 무엇인가요? | 네 맞습니다 | `think`(의아: 짧은 답). 말한 뒤 3초 기다렸다 Enter |
| 6 | 본인의 강점과 약점을 하나씩 말씀해 주세요. | 잘 모르겠습니다 넘어갈게요 | "네, 다음 질문으로 넘어가겠습니다." 꼬리질문 없음 |
| 7 | 마지막으로 궁금한 점 있으세요? | 연봉은 얼마인가요 | "(모의) 그 부분은 채용공고에 나와 있지 않아…" |
| — | (수고하셨습니다 → 코치 피드백 → 리포트 저장 → 종료 인사) | | `praise` / `concern` → `리포트: ...` |

---

## Windows 파트

PowerShell에서, 레포 최상위 폴더에서 실행한다. Python 3.11, NVIDIA GPU 기준으로 검증했다.

### Windows 설치

**0~2단계용**(이미지 모듈만):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r Image_Recognition\requirements.txt
```

**3단계부터**(음성 모듈 가상환경을 따로 쓴다):

1. [Voice_Interview/README.md](Voice_Interview/README.md)의 "실행" 절을 따라 설치한다: 가상환경, CUDA PyTorch, `requirements.txt`, `scripts\prepare_assets.ps1`(Qwen 모델·llama.cpp·검색 모델·Whisper를 받는다). MeloTTS(`scripts\setup_melo.ps1`)는 선택이다. 없으면 Windows 한국어 음성으로 말한다.
2. 같은 가상환경에 이미지 모듈 패키지를 한 번 더 설치한다:

```powershell
$py = "Voice_Interview\.venv\Scripts\python.exe"   # 기존 환경을 쓰면 "$env:REACHY_VOICE_HOME\.venv\Scripts\python.exe"
& $py -m pip install -r Image_Recognition\requirements.txt
$env:PYTHONUTF8 = '1'
```

새 PowerShell 창을 열면 `$py`와 `PYTHONUTF8`을 다시 설정한다.

**4단계부터**(시뮬레이터): Reachy Mini SDK를 설치하고 `REACHY_SIM_DAEMON`에 `reachy-mini-daemon.exe` 경로를 넣는다([Voice_Interview/README.md](Voice_Interview/README.md)).

### Windows 단계별 명령

| 단계 | 명령 | 확인 항목 |
|---|---|---|
| 0 | `python -m pytest -q Image_Recognition interview` | [0단계](#0단계-설치와-자동-시험) |
| 1 | `python main.py --resume samples\resume.txt --job samples\job.txt --no-vision` | [1단계](#1단계-흐름만-콘솔) |
| 2 | `python main.py --resume samples\resume.txt --job samples\job.txt` | [2단계](#2단계-웹캠-이미지-모듈) |
| 3-3 | `& $py main.py --resume samples\resume.txt --job samples\job.txt --voice local --no-vision` | [3단계](#3단계-마이크스피커-음성-모듈) |
| 3-4 | `& $py main.py --resume samples\resume.txt --job samples\job.txt --voice local` | [3단계](#3단계-마이크스피커-음성-모듈) |
| 3-5 | `& $py main.py --resume samples\resume.txt --job samples\job.txt --voice local --llm qwen` | [3단계](#3단계-마이크스피커-음성-모듈) |
| 4 | 먼저 `.\Voice_Interview\scripts\start_sim.ps1`, 그다음 `python main.py --resume samples\resume.txt --job samples\job.txt --no-vision --motion reachy` | [4단계](#4단계-시뮬레이터-모션) |
| 5 | 시뮬레이터를 띄운 채 `& $py main.py --resume samples\resume.txt --job samples\job.txt --voice local --llm qwen --motion reachy` | [5단계](#5단계-전부-함께-시연-구성) |

- 3-5단계: GPU(Vulkan)가 없으면 `--llm-cpu`를 붙인다.
- 3-5단계를 끝내거나 `q`로 끝낸 뒤 작업 관리자에 `llama-server.exe`가 남아 있지 않아야 한다.

---

## macOS 파트

터미널에서, 레포 최상위 폴더에서 실행한다. Apple Silicon(M1 이상) 기준이다.
Windows와 다른 점: Whisper 받아쓰기는 CPU로 돌고(맥 GPU 지원 없음), Qwen은 맥 GPU(Metal)를 쓴다. 기본 음성은 macOS 한국어 음성(Yuna)이다.

> 막히면 [docs/macfix.md](docs/macfix.md)와 터미널 출력을 AI 도우미(Claude, ChatGPT 등)에게 주고 해결을 맡긴다. AI가 따를 진단 순서·알려진 문제·코드 수정 규칙이 들어 있다.

### macOS 설치

**0~2단계용**(이미지 모듈만). Homebrew가 필요하다([brew.sh](https://brew.sh)).

```bash
brew install python@3.11 python-tk@3.11
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r Image_Recognition/requirements.txt
```

`python-tk@3.11`은 음성 모듈이 불러오는 tkinter다. 빠지면 3단계에서 `--voice local`이 시작되지 않는다.

**3단계부터**(음성 모듈 가상환경을 따로 쓴다):

```bash
cd Voice_Interview
python3.11 -m venv .venv
.venv/bin/python -m pip install torch -r requirements.txt   # 맥은 일반 PyTorch(CUDA 없음)
scripts/prepare_assets.sh   # Qwen 모델, Homebrew llama.cpp, 검색 모델, Whisper를 받는다(처음엔 오래 걸린다)
cd ..
```

```bash
py=Voice_Interview/.venv/bin/python
$py -m pip install -r Image_Recognition/requirements.txt
```

새 터미널 창을 열면 `py=...`를 다시 설정한다.

- **한국어 음성**: `say -v '?' | grep ko_KR`에 아무것도 안 나오면 시스템 설정 → 손쉬운 사용 → 읽기 및 말하기 → 시스템 음성 → 음성 관리에서 **Yuna**를 받는다.
- MeloTTS(`Voice_Interview/scripts/setup_melo.sh`)는 선택이다. 없거나 실패하면 macOS 한국어 음성으로 말한다.

**4단계부터**(시뮬레이터): 맥에서는 MuJoCo 화면에 `mjpython`이 필요하다(`reachy-mini-daemon --sim`으로는 창이 뜨지 않는다).
`pip install "reachy-mini[mujoco]"`로 SDK를 설치하면 `mjpython`도 함께 설치된다. 그 환경의 `mjpython`이 `PATH`에 없으면 `export REACHY_SIM_PYTHON=<mjpython 경로>`.

**권한**(처음 한 번): 2단계에서 카메라, 3단계에서 마이크 권한을 묻는다. **허용**한다. 권한은 실행한 앱(터미널, iTerm, VS Code 등)에 붙는다.
거부했으면 시스템 설정 → 개인정보 보호 및 보안 → 카메라(또는 마이크)에서 그 앱을 켜고, 터미널을 완전히 종료했다가 다시 연다.
마이크 권한 창이 뜬 동안 점검이 `마이크에서 소리가 들어오지 않습니다`로 끝날 수 있다. 허용한 뒤 한 번 더 실행한다.

### macOS 단계별 명령

| 단계 | 명령 | 확인 항목 |
|---|---|---|
| 0 | `python -m pytest -q Image_Recognition interview` | [0단계](#0단계-설치와-자동-시험) |
| 1 | `python main.py --resume samples/resume.txt --job samples/job.txt --no-vision` | [1단계](#1단계-흐름만-콘솔) |
| 2 | `python main.py --resume samples/resume.txt --job samples/job.txt` | [2단계](#2단계-웹캠-이미지-모듈) |
| 3-3 | `$py main.py --resume samples/resume.txt --job samples/job.txt --voice local --no-vision` | [3단계](#3단계-마이크스피커-음성-모듈) |
| 3-4 | `$py main.py --resume samples/resume.txt --job samples/job.txt --voice local` | [3단계](#3단계-마이크스피커-음성-모듈) |
| 3-5 | `$py main.py --resume samples/resume.txt --job samples/job.txt --voice local --llm qwen` | [3단계](#3단계-마이크스피커-음성-모듈) |
| 4 | 먼저 `Voice_Interview/scripts/start_sim.sh`, 그다음 `python main.py --resume samples/resume.txt --job samples/job.txt --no-vision --motion reachy` | [4단계](#4단계-시뮬레이터-모션) |
| 5 | 시뮬레이터를 띄운 채 `$py main.py --resume samples/resume.txt --job samples/job.txt --voice local --llm qwen --motion reachy` | [5단계](#5단계-전부-함께-시연-구성) |

- 3-5단계: `--llm-cpu`는 붙이지 않는다(맥 GPU를 쓴다).
- 3-5단계를 끝내거나 `q`로 끝낸 뒤 `pgrep llama-server`가 아무것도 출력하지 않아야 한다.
- 시작 메시지가 `[음성] Whisper small · CPU 준비`, `[음성] TTS macOS 한국어 준비`(MeloTTS를 설치했으면 `MeloTTS`)면 정상이다.

Linux는 macOS 명령과 같다(0~2단계). 시뮬레이터는 다른 터미널에서 `reachy-mini-daemon --sim --no-media`.

---

## 단계별 확인 항목 (공통)

명령은 위 운영체제 파트의 표를 본다.

### 0단계: 설치와 자동 시험

- [ ] `118 passed`가 나온다(통합 46 + 이미지 72). 웹캠·마이크·로봇 없이 가짜 부품으로 면접 전체 흐름과 예외 처리를 확인한다.
  맥 분기(`interview/test_mac.py`)는 Windows에서도 함께 시험한다. 음성 모듈 패키지가 없는 가상환경이면 `117 passed, 1 skipped`가 정상이다.

### 1단계: 흐름만 (콘솔)

로봇 말은 화면에 `[로봇] ...`으로 찍히고, 답변은 키보드로 쳐서 Enter. 웹캠·마이크를 쓰지 않는다.

- [ ] 답변 대본 1∼7이 표의 "기대 반응"대로 나온다
- [ ] 마지막 줄에 `리포트: sessions/interview_.../report.txt`가 나오고, 파일에 `(모의) 2번 답변에서 군말이 1번 나왔어요.`가 있다
- [ ] 중간에 `q`+Enter를 치면 `[진행] 종료 키로 면접을 끝냈습니다.` 후 바로 끝난다(따로 한 번 더 실행해서 확인)

### 2단계: 웹캠 (이미지 모듈)

노트북 정면에 1 m 안으로 앉는다(얼굴과 어깨가 화면에 보이게).

- [ ] "셋, 둘, 하나." 뒤 **5초 동안 화면을 보며 가만히** 있으면 "좋습니다."(캘리브레이션 성공)
- [ ] 복장 점검 멘트 `(모의) 단정한 복장입니다. 좋습니다.`가 나온다(웹캠 사진 한 장을 찍었다는 뜻)
- [ ] 답변 대본대로 진행하되, **답변 4(지원 동기)를 하는 동안에는 고개를 옆으로 돌려 다른 곳을 본다**
- [ ] `report.txt`의 `카메라 측정 결과` 답변별 줄에서 **답변 4의 정면 비율이 다른 답변보다 낮다**
- [ ] 따로 한 번 더: 캘리브레이션 때 **카메라를 손으로 가린다** → "얼굴이 화면에 잘 보이도록 노트북 정면에 앉아 주세요. 다시 측정합니다…" → 손을 떼고 가만히 → "좋습니다."
- [ ] `[이미지] 분석 속도가 ... fps로 낮아` 로그가 **나오지 않는다**(나오면 그 숫자를 기록)

웹캠·이미지 모듈만 따로 자세히 시험하려면 [Image_Recognition/README.md](Image_Recognition/README.md).

### 3단계: 마이크·스피커 (음성 모듈)

음성 모듈 가상환경(`$py`)으로 실행한다. 명령 표의 3-3(웹캠 없이 음성만) → 3-4(웹캠까지) → 3-5(로컬 Qwen) 순서다.

**3-3. 웹캠 없이 음성만**

- [ ] 시작할 때 `[음성] Whisper small · GPU 준비`(GPU가 없거나 macOS면 `CPU`)와 `[음성] TTS MeloTTS 준비`(또는 `Windows 한국어`·`macOS 한국어`)가 나온다
- [ ] 로봇 말이 **스피커로 끝까지** 나오고, 다 끝난 뒤에 `(답변이 끝나면 Enter…)`가 나온다
- [ ] 답변 대본을 **말로** 하고 Enter. 표의 기대 반응이 나온다(받아쓰기가 틀리면 반응이 달라질 수 있다. 그때는 아래 받아쓰기를 기록)
- [ ] 답변 중 잠깐(1초쯤) 멈추면 `[모션] nod`(맞장구)가 찍힌다. 5초 넘게 말이 없으면 `[모션] antenna_wiggle`
- [ ] Enter 뒤 `[음성] 받아쓰기 마무리 N초`의 N을 답변마다 기록한다
- [ ] `report.txt`·`result.json`의 `transcript`(받아쓰기)를 대본과 비교한다. 특히 **"음"(군말)과 "30퍼센트"(숫자)가 남아 있는지**
- [ ] 답변 하나를 3분 넘게 이어 말하면 "답변 정리해 주시겠어요?" 안내가 나오고, 30초 뒤 자동으로 넘어간다(선택)

**3-4. 웹캠까지 함께**: 2단계 항목도 함께 본다.

**3-5. 로컬 Qwen LLM**(음성 모듈의 llama.cpp + Qwen3 4B). 설치 때 `prepare_assets`로 모델·런타임을 받아 두었어야 한다. 이번에는 대본 없이 **자기 이야기로 자유롭게** 답한다.

- [ ] 장치 점검에서 LLM 서버가 뜬다(처음엔 모델을 불러오느라 오래 걸린다. 실패하면 `장치 점검 실패: LLM: ...` → `Voice_Interview/runtime/server.log`를 음성 담당에게)
- [ ] 장치 점검이 오류 없이 끝난다. 실행부터 첫 멘트("면접을 준비하고 있습니다")까지 걸린 시간을 초로 적는다(Whisper·TTS·Qwen을 동시에 불러온다. 두 번째 실행 시간도 함께)
- [ ] 질문 3개가 **샘플 자소서·공고 내용**(음성 인식, 지연 시간, 팀 협업 등)을 바탕으로 나오고 서로 겹치지 않는다
- [ ] 꼬리질문이 **방금 한 답변**을 이어서 묻는다. 꼬리질문에 답한 뒤에는 꼬리질문이 또 나오지 않는다
- [ ] 반응 모션이 답변 내용과 어울린다: 힘들었던 경험 → `nod (slow)`, 수치·성과 → `praise`, 동떨어진 답 → `think`
- [ ] "다시 말씀해 주시겠어요?"라고 하면 질문을 다시 읽고, "모르겠습니다, 넘어갈게요"면 다음 질문으로 간다
- [ ] 복장 점검은 로봇이 아무 말 없이 건너뛰고 `[진행] 사진을 볼 수 없는 LLM이라 복장 점검을 건너뜁니다` 로그만 남는다(텍스트 모델이라 정상)
- [ ] "마지막으로 궁금한 점"에 공고에 없는 걸 물으면(예: 연봉) **지어내지 않고** 확인이 어렵다고 답한다. 질문 대신 포부("뽑아 주시면 열심히 하겠습니다")를 말하면 짧게 감사 인사로 받는다
- [ ] 종합 피드백이 끝나면 질문을 받지 않고 바로 끝인사로 넘어간다
- [ ] 로봇이 읽는 질문·답에 한자 같은 외국 글자가 없다. 섞이면 `[LLM] ...에 한국어가 아닌 글자가 섞여 대체 문장을 씁니다` 로그와 함께 기본 문장으로 바뀐다
- [ ] 일부러 "음", "어"를 여러 번 섞어 답하고, 피드백의 군말 횟수와 `result.json`의 `fillers`가 실제와 비슷한지 적는다(Whisper에 군말 섞인 힌트를 준다)
- [ ] 종합 피드백은 "잘한 점은 N번 답변이에요"처럼 말하고 받아쓰기를 읽지 않는다. `report.txt`의 `(근거)` 줄에서 **N번과 인용한 말이 실제 답변과 맞는다**
- [ ] `[LLM] JSON이 아닌 응답` 로그가 나오면 그 줄을 그대로 공유한다(마지막 질문 실패 원인 확인용)
- [ ] 정면 비율·자세·군말 숫자가 `report.txt`의 `카메라 측정 결과`와 같다(숫자는 LLM이 아니라 측정값으로 만든다)
- [ ] 끝나거나 `q`로 끝낸 뒤 `llama-server`가 남아 있지 않다(확인 방법은 운영체제 파트)
- [ ] 질문 생성(시작 전), 답변 뒤 반응까지, 피드백까지 걸린 시간을 기록한다

### 4단계: 시뮬레이터 (모션)

시뮬레이터를 먼저 띄운다. 음성 모듈의 시작 스크립트는 웹캠을 차지하지 않게(`--no-media`) 띄운다. `--mockup-sim`은 웹캠을 차지하므로 쓰지 않는다.

- [ ] 장치 점검을 통과한다(데몬이 없으면 `장치 점검 실패: 로봇: ...`이 나오고 시작하지 않는다)
- [ ] 시뮬레이터 속 로봇이 인사(greet)·끄덕임(nod)·칭찬(praise) 등에서 움직인다. 각도는 **임시값**이라 모양보다 "움직이는가, 대화가 멈추지 않는가"를 본다
- [ ] 면접이 끝나거나 `q`로 끝내면 기본 자세로 돌아온다

### 5단계: 전부 함께 (시연 구성)

시연 노트북에서 웹캠·마이크·시뮬레이터를 모두 켠다(음성 모듈 가상환경).

- [ ] 끝까지 진행된다(`--llm qwen`이라 대본과 반응은 다를 수 있다. 끝까지 멈추지 않는지가 핵심)
- [ ] `[이미지] 분석 속도` 경고가 나오는지, `받아쓰기 마무리 N초`가 3단계보다 늘어나는지 기록한다(음성·이미지·시뮬레이터가 CPU·GPU를 나눠 쓴다)
- [ ] Enter를 누른 뒤 로봇이 반응하기까지 체감 대기 시간을 기록한다

## 결과 공유

단계마다 아래를 팀 채널에 올린다. 실패한 항목이 있으면 **터미널 출력 전체**를 같이 올린다(`report.txt`는 받아쓰기가 있으니 팀 안에서만).

```
[단계] 3 / OS: Windows 11 (또는 macOS 15, M2) / GPU: RTX 3060 / 웹캠: 노트북 내장 / 마이크: 헤드셋
[통과] 장치 점검, TTS 재생, 맞장구, ...
[실패] (항목) — (실제로 나온 것)
[받아쓰기 마무리] 1.2 / 0.9 / 1.5 / ... 초
[받아쓰기 차이] "음 응답 속도를 30퍼센트" → "응답 속도를 30% 줄였습니다"
[분석 속도 경고] 없음 / 있음(N fps)
[시작 시간] 첫 실행 N초 / 두 번째 N초 (5단계, Qwen)
```

## 문제 해결

**공통**

| 증상 | 해결 |
|---|---|
| `장치 점검 실패: 카메라: 웹캠을 열 수 없습니다` | 화상 회의·카메라 앱·`--mockup-sim` 시뮬레이터처럼 웹캠을 쓰는 프로그램을 끈다. 그래도 안 되면 `--camera 1` |
| `음성 모듈(local)을 불러올 수 없습니다` | 음성 모듈 가상환경의 python(`$py`)으로 실행했는지 확인한다(운영체제 파트의 설치) |
| `장치 점검 실패: 마이크·스피커: ...` | 기본 입력·출력 장치를 확인한다(Windows: 사운드 설정, macOS: 시스템 설정 → 사운드). 메시지를 그대로 공유한다 |
| `장치 점검 실패: LLM: 로컬 LLM 런타임 또는 모델 파일을 찾을 수 없습니다` | 운영체제 파트 설치의 `prepare_assets`를 다시 실행한다 |
| `[음성] MeloTTS 실패, ... 음성 사용` | MeloTTS 설치 문제. 면접은 운영체제 음성으로 계속된다. `Voice_Interview/runtime/melo.log`를 음성 담당에게 |
| Whisper를 처음 불러올 때 오래 걸리거나 실패 | 운영체제 파트 설치의 `prepare_assets`로 모델을 미리 받는다 |
| 캘리브레이션이 두 번 다 실패 | 1 m 안, 얼굴·어깨가 보이게, 측정 5초 동안 말하지 말고 가만히. 어두우면 조명을 켠다 |
| `장치 점검 실패: 로봇: ...` | 시뮬레이터(데몬)가 `127.0.0.1:8000`에서 떠 있는지 확인한다(4단계) |
| `자소서가 너무 짧습니다` | 자소서는 100자 이상이어야 한다. 먼저 `samples/resume.txt`로 시험한다 |

**Windows**

| 증상 | 해결 |
|---|---|
| `.venv\Scripts\Activate.ps1`이 실행 정책 오류로 막힘 | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` 후 다시 |
| 3-5단계에서 LLM 서버가 뜨지 않음(GPU 오류) | `--llm-cpu`를 붙인다. `Voice_Interview/runtime/server.log`를 음성 담당에게 |
| `No Korean Windows TTS voice installed` | 설정 → 시간 및 언어 → 언어 및 지역에서 한국어를 추가하고 음성(텍스트 음성 변환)을 설치한다 |

**macOS**

| 증상 | 해결 |
|---|---|
| `장치 점검 실패: 카메라: 웹캠에서 영상이 오지 않습니다` | 시스템 설정 → 개인정보 보호 및 보안 → 카메라에서 터미널을 켜고 터미널을 다시 연다 |
| `장치 점검 실패: 마이크·스피커: 마이크에서 소리가 들어오지 않습니다` | 시스템 설정 → 개인정보 보호 및 보안 → 마이크에서 터미널을 켜고 터미널을 다시 연다. 마이크 음소거도 확인한다 |
| `No Korean macOS voice installed` | 시스템 설정 → 손쉬운 사용 → 읽기 및 말하기 → 시스템 음성 → 음성 관리에서 Yuna를 받는다 |
| `ModuleNotFoundError: No module named '_tkinter'` | `brew install python-tk@3.11` 후 다시 |
| `prepare_assets.sh`가 `Install Homebrew`로 멈춤 | [brew.sh](https://brew.sh)에서 Homebrew를 설치하고 다시 실행한다(llama.cpp를 brew로 설치한다) |
| `start_sim.sh`가 `Install "reachy-mini[mujoco]"`로 멈춤 | SDK 환경에 `pip install "reachy-mini[mujoco]"`, 또는 `REACHY_SIM_PYTHON`에 `mjpython` 경로를 넣는다 |
| `Permission denied`(스크립트 실행) | `chmod +x Voice_Interview/scripts/*.sh` |

## 옵션

| 옵션 | 뜻 | 지금 고를 수 있는 값 |
|---|---|---|
| `--resume` / `--job` | 자소서(필수, UTF-8, 100자 이상) / 채용공고(선택) 텍스트 파일 | |
| `--llm` | 쓸 LLM | `mock`(모의 LLM, 기본), `qwen`(음성 모듈의 로컬 Qwen3 4B, Windows·macOS). `--llm-cpu`면 GPU 없이 |
| `--voice` | 쓸 음성 모듈 | `console`(화면 출력·키보드 입력, 기본), `local`(음성 모듈, Windows·macOS) |
| `--motion` | 모션 백엔드 | `none`(화면에 모션 이름만, 기본), `reachy`(데몬 `--daemon-url`, 기본 `http://127.0.0.1:8000`) |
| `--no-vision` | 웹캠 없이 진행 | 캘리브레이션·복장 점검을 건너뛰고 시선·자세 지표 없이 피드백 |
| `--camera` | 웹캠 번호 | 기본 `0` |
| `--out` | 리포트 폴더 | 기본 `sessions/` |

---

# 개발자 참고

### 면접 흐름 (`interview/flow.py`, 기획안 MVP 사용자 흐름)

| 단계 | 로봇이 하는 일 | 모션 |
|---|---|---|
| 준비 | 질문 3개를 미리 만든다(실패하면 기본 질문 3개) | think → greet |
| 캘리브레이션 | 카운트다운 → 5초 측정 → 실패하면 이유에 맞는 안내(가만히/가까이/정면에) 후 1회 재측정(자세만 실패하면 자세 분석만 끔) | nod |
| 복장 점검 | 웹캠 사진 한 장 → LLM → 안내 | praise / concern |
| 면접(면접관) | 질문 → 답변(녹음·시선·자세 측정, VAD 맞장구) → 분석 → 감정 반응 → 꼬리질문 1회 | attention → (nod 맞장구) → think → 공감 nod slow / 흥미 praise / 의아 think |
| 마지막 질문 | "궁금한 점 있으세요?"에 답한다 | attention, think |
| 면접 종료 | "수고하셨습니다." → 코치로 전환 | nod slow |
| 종합 피드백(코치) | 항목별 칭찬·아쉬움 + 리포트 저장 | praise / concern |
| 종료 인사 | | greet |

예외 처리(기획안 P0·P1): LLM 실패 시 1회 재시도 후 대체값, 감정 라벨이 4개 값이 아니면 중립,
"다시 말씀해 주시겠어요?"면 질문 다시 읽기(1회), "모르겠습니다, 넘어갈게요"면 꼬리질문 없이 다음 질문,
답변이 3초 미만이거나 비면 "조금 더 말씀해 주시겠어요?"(1회), TTS 중에는 녹음하지 않음,
모션은 별도 스레드(실패해도 대화 계속, 맞장구는 다른 모션 중이면 버림).
로봇이 읽을 LLM 문장(질문·꼬리질문·마지막 질문 답·피드백)에 한자·가나가 섞이면 기본 문장으로 바꿈,
카메라 분석이 10 fps보다 느리거나 웹캠이 끊기면 `[이미지]` 로그로 알리고 면접은 계속한다(끊긴 뒤 시선·자세 지표는 없음).

### 모듈 연결하기

통합 흐름은 아래 인터페이스만 부른다. 각 담당은 인터페이스를 구현해 등록하면 되고, `flow.py`는 고치지 않는다.

#### LLM (`interview/llm.py`) — 로컬 Qwen 연결함(`--llm qwen`)

`LLM` 인터페이스의 메서드 7개를 구현해 `LLMS`에 등록한다(예: `"gemini": lambda cpu: GeminiLLM()`). 그러면 `--llm gemini`로 쓸 수 있다.
끝날 때 정리할 것이 있으면 `close()`도 둔다(통합 흐름이 마지막에 부른다).

음성 담당의 로컬 Qwen은 `interview/llm_local.py`의 `QwenLLM`으로 감싸 `qwen`으로 등록했다(`Voice_Interview` 코드는 고치지 않는다).

| 단계 | `QwenLLM`이 하는 일 |
|---|---|
| 장치 점검 | `LocalLlm.start()`로 llama.cpp 서버를 띄우고 검색 모델(e5)을 미리 불러온다 |
| 질문 생성 | 질문마다 주제(`QUESTION_TOPICS`: 주요 경험과 직무 / 지원 동기와 역량 / 협업과 어려움 해결)로 자소서·공고 근거 문단을 찾고, 주제를 적은 새 프롬프트(`QUESTION_SYSTEM`)로 만든다. 앞 질문과 글자 유사도 50% 이상이거나 한자가 섞이면 그 질문을 알려 주고 한 번 다시 만들고(온도 0이라 같은 요청이면 같은 답이 나온다), 그래도 그러면 그 주제의 기본 질문 |
| 답변 분석 | 감정·의도는 새 프롬프트(`REACT_SYSTEM`, 값은 스키마로 4개·3개 중 하나). 넘어가기·다시 듣기는 그런 말(`SKIP_RE`·`REPEAT_RE`)이 실제로 있을 때만 인정하고, 없으면 답변으로 보고 중립이던 감정은 의아로 바꾼다. 꼬리질문은 본 질문의 답일 때만 `question()`. 군말은 규칙(`count_fillers`)으로 센다 |
| 복장 점검 | 텍스트 모델이라 말없이 건너뛴다(`sees_images = False`. 사진을 보려면 비전 모델 필요) |
| 마지막 질문 | 새 프롬프트(`CANDIDATE_SYSTEM`). 자료에 없는 것은 지어내지 않게 한다. 포부 같은 마지막 한마디는 감사 인사로 받는다 |
| 종합 피드백 | 내용은 음성 모듈 `feedback()`과 같은 방식(답변 발췌를 근거로 잘한 점·보완할 점)을 `_content_feedback()`에서 부른다. 출력 한도 768토큰, 발췌문 40자(스키마로 강제), JSON이 잘리면 한 번 더 받는다. 받아쓰기는 군말을 빼고 넘기고, 발췌문은 띄어쓰기·문장부호·군말을 빼고 답변에 있는지 본다. 없으면 근거 줄만 빼고 설명은 말한다. 발췌문은 소리로 읽지 않고 리포트의 `(근거)` 줄에만 남기며, 잘한 점과 보완할 점이 같은 구절이면 "같은 답변에서"로 이어 말한다. 군말·시선·자세는 측정값으로 문장을 만든다 |
| 종료 | `close()`로 llama.cpp 서버를 끈다 |

음성 모듈의 `LocalLlm`·`Search` 메서드 이름·인자를 바꾸면 `llm_local.py`도 맞춰야 한다. 내용 피드백 프롬프트는 음성 모듈 `FEEDBACK_SYSTEM`을 바탕으로 했으니 그쪽을 고치면 함께 살핀다.

| 메서드 | 쓰는 단계 | 돌려줄 값 |
|---|---|---|
| `check()` | 장치 점검 | 문제가 없으면 `None`, 있으면 원인 문자열 |
| `generate_questions(resume, job, n)` | 준비 | 질문 n개 |
| `analyze_answer(question, recording, context)` | 답변마다 | `transcript`, `filler_count`, `fillers`, `tone_notes`, `emotion`(공감/흥미/의아/중립), `intent`(answer/repeat/skip), `follow_up` |
| `check_outfit(jpeg)` | 복장 점검 | `{"ok", "comment"}` |
| `answer_candidate(recording, context)` | 마지막 질문 | 로봇이 말할 답 |
| `feedback(report)` | 종합 피드백 | `{"items": [{"text", "tone": praise/concern}], "report"}` |

- `recording`에는 오디오(`audio`, WAV 바이트)와 음성 모듈의 받아쓰기(`transcript`) 중 있는 것이 들어온다. Gemini처럼 오디오를 직접 받는 LLM이면 `audio`를, 텍스트 LLM이면 `transcript`를 쓴다.
- `context["persona"]`는 면접 중 `interviewer`, 종료 멘트 뒤 `coach`다. 프롬프트 말투를 여기에 맞춘다.
- `report`의 값 중 `None`은 측정하지 못한 것이다. 프롬프트에서 언급하지 않게 한다. 카메라 측정은 `report["vision_text"]`에 한국어 글로도 들어 있다.
- 재시도·응답 검사·대체값은 `SafeLLM`이 처리하므로, 구현은 정상 응답만 신경 쓰면 된다. 발화 속도(분당 음절)는 통합 쪽이 받아쓰기로 계산한다.

#### 음성 (`interview/voice.py`) — 연결함(`--voice local`)

`Voice` 인터페이스를 구현해 `VOICES`에 등록한다. 음성 담당의 `Voice_Interview/`는 `interview/voice_local.py`의 `LocalVoice`로
감싸 `local`로 등록했다(`Voice_Interview` 코드는 고치지 않고 `load_whisper_model`·`transcribe_whisper`·`MeloWorker`·`synthesize`를 그대로 쓴다).
Whisper는 '음', '어'를 지우고 받아쓰는 버릇이 있어, 군말이 섞인 예시 문장(`FILLER_HINT`)을 `hotwords` 힌트로 준다. 음성 모듈 설정(`config/default.json`)의 `hotwords`에 값이 있으면 그것을 쓴다.
음성 모듈 쪽 함수 이름·인자를 바꾸면 `voice_local.py`도 맞춰야 한다.

| 메서드 | 할 일 |
|---|---|
| `check()` | 마이크·스피커 점검. 문제가 없으면 `None` |
| `say(text)` | TTS. **재생이 끝날 때까지 기다린다** |
| `start_recording(on_pause, on_long_silence)` | 녹음 시작(바로 돌아온다). VAD로 짧은 멈춤이면 `on_pause()`, 긴 침묵이면 `on_long_silence()`를 부른다(맞장구 모션) |
| `pause_recording()` / `resume_recording()` | 3분 초과 안내 멘트 동안 녹음을 멈췄다 잇는다 |
| `stop_recording()` | `Recording(duration_s, audio, transcript)`을 돌려준다. 받아쓰기는 군말을 지우지 않는다 |
| `close()` | 장치를 놓는다 |

#### 모션 (`interview/motion.py`) — 모션 담당이 다듬기

모션 ID 7종(`greet`, `attention`, `nod`, `antenna_wiggle`, `think`, `praise`, `concern`)은 기획안 모션 시나리오 표와 같다.
`--motion reachy`는 데몬의 `/api/move/goto`로 `KEYFRAMES`의 자세를 차례로 보낸다. **각도는 흐름 확인용 임시값**이라, 실제 동작은 모션 담당이 `KEYFRAMES`(또는 `ReachyMotion.play`)를 바꿔 정한다.

#### 이미지 (`interview/image.py`)

`Image_Recognition/vision.py`의 `Vision`을 그대로 쓴다. 사용법과 지표는 [Image_Recognition/README.md](Image_Recognition/README.md) 9장.

## 남은 일

- 로컬 Qwen 실제 시험(3-5단계): 반응·꼬리질문·피드백 품질과 지연 시간. 말 속도 기준(지금은 리포트에만 적는다), 정면 비율·자세 피드백 문턱 정하기
- 복장 점검: 텍스트 모델(Qwen)로는 못 한다. 비전 모델을 쓸지 정하기
- 팀원 테스트 결과로 조정: VAD 문턱(소리 크기·0.7초·5초), 캘리브레이션·시선·자세 문턱, 받아쓰기 마무리 시간
- 모션 동작 확정(`KEYFRAMES`)
- 화면 UI: 지금은 콘솔(Enter·q)이다. 자소서 붙여넣기 화면 등이 필요하면 `main.py` 앞단에 붙인다
