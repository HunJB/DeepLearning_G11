# macfix

> 이 문서는 **AI 도우미가 읽는 지침서**다. 맥을 쓰는 팀원이 이 파일과 터미널 출력을 AI에게 주면,
> AI는 이 지침대로 면접 로봇(`main.py`)이 macOS에서 돌도록 문제를 찾고 고친다.
> 사람이 읽어도 되지만, 사람용 설치 안내는 [README.md의 macOS 파트](../README.md#macos-파트)다.

---

## 0. AI에게: 먼저 지킬 것

1. **고치는 우선순위**: 환경(설치·권한·경로) → 설정(환경 변수) → 코드. 대부분의 맥 문제는 코드가 아니라 환경 문제다.
2. **Windows를 깨지 않는다.** 이 프로젝트는 Windows 기준으로 만들어졌고 팀원 대부분이 Windows다.
   코드를 고쳐야 하면 반드시 **맥에서만 타는 분기**로 넣는다(`settings.MAC` 또는 `sys.platform == "darwin"`). Windows 경로·명령·동작은 그대로 둔다.
3. **최소 변경.** 원인과 직접 관련된 줄만 고친다. 리팩터링·정리·이름 바꾸기·면접 흐름·기준값 변경은 하지 않는다.
4. **음성 모듈(`Voice_Interview/`)은 음성 담당의 코드다.** 운영체제 분기 말고는 고치지 않는다. 고쳤으면 무엇을 왜 고쳤는지 팀에 알리라고 사용자에게 말한다.
5. **확인 장치를 끄지 않는다.** 장치 점검(카메라 첫 프레임, 마이크 무음 점검, LLM 서버 상태)을 지우거나 우회해서 "통과"시키지 않는다. 점검이 실패하면 원인을 고친다.
6. **하지 않는 것**: `sudo pip`, 시스템 Python에 설치, `--break-system-packages`, 모델·가상환경 삭제(다시 받는 데 오래 걸린다. 지우기 전에 사용자에게 묻는다), `main` 브랜치에 직접 커밋·푸시.
7. **개인정보**: `sessions/` 안의 `report.txt`·`result.json`에는 답변 받아쓰기가 있다. 자소서(`--resume`)도 개인 자료다. 진단에 꼭 필요한 줄만 보고, 사용자에게 전체 내용을 붙여 넣으라고 하지 않는다.
8. **추측으로 단정하지 않는다.** 아래 "확인 안 된 지점"은 맥 실기기에서 검증되지 않았다. 증상이 그쪽이면 진단 명령으로 확인하고 말한다.

---

## 1. 프로젝트 한눈에

Reachy Mini 면접 연습 로봇. 단일 Python 프로세스(`main.py`)가 장치 점검 후 면접을 진행한다.

| 위치 | 내용 |
|---|---|
| `main.py` | 진입점. 옵션: `--resume`(필수) `--job` `--llm mock\|qwen` `--llm-cpu` `--voice console\|local` `--motion none\|reachy` `--daemon-url` `--no-vision` `--camera N` `--out` |
| `interview/flow.py` | 면접 흐름, `check_devices()`(카메라·마이크·로봇·LLM 점검을 동시에. **카메라만 메인 스레드**) |
| `interview/voice_local.py` | `--voice local`: Whisper 받아쓰기, TTS(MeloTTS → 운영체제 음성), 마이크 녹음, 마이크 무음 점검 |
| `interview/llm_local.py` | `--llm qwen`: 음성 모듈의 `LocalLlm`(llama.cpp 서버 + Qwen3 4B)과 `Search`(e5 검색) |
| `interview/motion.py` | `--motion reachy`: Reachy Mini 데몬 REST(`127.0.0.1:8000`) |
| `Image_Recognition/` | 웹캠(OpenCV) + MediaPipe로 시선·자세. `camera.py`가 웹캠을 연다 |
| `Voice_Interview/src/reachy_interview/` | 음성 모듈. 맥 분기는 아래 2절 |
| `Voice_Interview/scripts/*.sh` | 맥 스크립트: `prepare_assets.sh`, `setup_melo.sh`, `run.sh`, `start_sim.sh` |
| `interview/test_mac.py` | 맥 분기 시험(리눅스·Windows에서도 `sys.platform`을 바꿔 돈다) |

**가상환경이 두 개다.**

| 가상환경 | 쓰는 단계 | python |
|---|---|---|
| 레포 최상위 `.venv` | 0~2단계(이미지 모듈, 모의 LLM, 콘솔) | `.venv/bin/python` |
| `Voice_Interview/.venv` | 3단계 이후(`--voice local`, `--llm qwen`) | README에서 `py=Voice_Interview/.venv/bin/python`로 부른다 |

`--voice local`이나 `--llm qwen`을 최상위 `.venv`로 실행하면 `음성 모듈(local)을 불러올 수 없습니다` / `LLM(qwen)을 불러올 수 없습니다`가 난다. 먼저 어느 python으로 실행했는지 확인한다.

---

## 2. 맥에서 달라지는 곳 (코드 위치)

| 항목 | Windows | macOS | 코드 |
|---|---|---|---|
| 운영체제 판단 | | `MAC = sys.platform == "darwin"` | `Voice_Interview/src/reachy_interview/settings.py` |
| 가상환경 python | `Scripts/python.exe` | `bin/python` | `settings.VENV_PYTHON`, `TTS_PYTHON` |
| 콘솔 창 숨김 | `CREATE_NO_WINDOW` | 없음(`{}`) | `settings.NO_WINDOW` |
| llama.cpp 서버 | `runtime/llama/**/llama-server.exe`(Vulkan) | `runtime/llama/**/llama-server` 또는 `PATH`(Homebrew) | `llm.py` `LocalLlm.start()` |
| LLM GPU | `--device Vulkan0` | 지정 안 함(Metal 기본, `-ngl 99`) | `llm.py` |
| Whisper 장치 | CUDA(통합은 자동 판단) | CPU int8 | `voice_local.py` `check()`, `settings.WHISPER_DEVICE`(데모용) |
| 기본 음성 | `speak.ps1`(Windows 한국어 음성) | `say -v <한국어 음성> --file-format=WAVE --data-format=LEI16@22050 -o <wav> -f <txt>` | `tts.py` `synthesize()`, `mac_voice()` |
| 음성 이름 | `Windows 한국어` | `macOS 한국어` | `tts.SYSTEM_VOICE` |
| MeloTTS 캐시 | `%LOCALAPPDATA%\ReachyVoice` | `~/Library/Caches/ReachyVoice` | `melo_speak.py`, `setup_melo.sh` |
| 모델 받기 | `curl.exe` | `curl` | `scripts/fetch_llm.py` |
| 시뮬레이터 | `reachy-mini-daemon.exe` | `mjpython -m reachy_mini.daemon.app.main --sim --no-media ...` | `scripts/start_sim.sh` |
| 카메라 권한 | — | OpenCV가 **메인 스레드에서만** 권한을 물을 수 있다 → 카메라는 메인 스레드에서 연다 | `interview/flow.py` `check_devices()` |
| 마이크 권한 | — | 권한이 없으면 오류 없이 **0만** 들어온다 → 0.3초 녹음해 전부 0이면 실패 | `voice_local.py` `check()` |

파일 위치:
- 모델: `Voice_Interview/models/llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf`, `Voice_Interview/models/e5/`. Whisper는 Hugging Face 캐시(`~/.cache/huggingface`)
- 로그: `Voice_Interview/runtime/server.log`(llama.cpp), `runtime/melo.log`(MeloTTS), `runtime/sim.log`(시뮬레이터)
- 환경 변수: `REACHY_VOICE_HOME`(음성 모듈 자산 위치, 기본 `Voice_Interview/`), `REACHY_SIM_PYTHON`(mjpython 경로)

---

## 3. 진단 순서

### 3-1. 먼저 받을 정보

사용자에게 아래를 실행해 출력을 달라고 한다(레포 최상위에서).

```bash
sw_vers; uname -m
py=Voice_Interview/.venv/bin/python
$py -c "import sys, platform; print(sys.version); print(platform.machine())"
$py -m pip list 2>/dev/null | grep -i -E "torch|faster-whisper|ctranslate2|sounddevice|mediapipe|opencv|transformers|langchain|numpy"
which llama-server; llama-server --version 2>&1 | tail -2
say -v '?' | grep ko_KR
git branch --show-current; git log --oneline -1
```

그리고 **실패한 명령과 터미널 출력 전체**, 몇 단계(README의 0~5, 3-3/3-4/3-5)였는지.

확인할 것:
- `uname -m`과 `platform.machine()`이 둘 다 `arm64`여야 한다. Python이 `x86_64`면 Rosetta로 도는 Intel용 Python이다 → Homebrew(`/opt/homebrew`)의 `python3.11`로 가상환경을 다시 만든다.
- Python은 3.11이어야 한다(음성 모듈 검증 버전).
- 브랜치는 맥 지원이 들어간 `Optimization`(또는 이를 합친 브랜치)이어야 한다. `git log`에 "macOS 지원" 커밋이 없으면 오래된 코드다.

### 3-2. 부품 하나씩 따로 시험

실패한 부품만 떼어 시험해 원인을 좁힌다. 전부 레포 최상위에서.

| 부품 | 명령 | 정상 |
|---|---|---|
| tkinter | `$py -c "import tkinter; print('ok')"` | `ok` |
| 카메라 | `$py -c "import cv2; c=cv2.VideoCapture(0); print(c.isOpened(), c.read()[0])"` | `True True` |
| 마이크 | `$py -c "import sounddevice as sd; x=sd.rec(16000, samplerate=16000, channels=1, blocking=True); print(abs(x).max())"` | 0보다 큰 수 |
| 스피커 | `afplay /System/Library/Sounds/Ping.aiff` | 소리가 난다 |
| macOS 음성 | `say -v Yuna --file-format=WAVE --data-format=LEI16@22050 -o /tmp/t.wav -f <(echo 안녕하세요) && afplay /tmp/t.wav` | 한국어로 말한다 |
| 음성 모듈 TTS | `PYTHONPATH=Voice_Interview/src $py -c "from reachy_interview.tts import synthesize, SYSTEM_VOICE; synthesize('안녕하세요', '/tmp/t2.wav', SYSTEM_VOICE)" && afplay /tmp/t2.wav` | 한국어로 말한다 |
| Whisper | `$py -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8'); print('ok')"` | `ok` |
| llama.cpp | `llama-server -m Voice_Interview/models/llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --host 127.0.0.1 --port 8099 -c 4096 -np 1 -ngl 99 --no-ui` 후 다른 창에서 `curl -s 127.0.0.1:8099/health` | `{"status":"ok"}` |
| 데몬 | `curl -s http://127.0.0.1:8000/api/daemon/status` | `"state":"running"`, `"simulation_enabled":true` |
| 통합 자동 시험 | `$py -m pytest -q Image_Recognition interview` | `118 passed` |

카메라·마이크 시험은 **사용자가 직접 연 터미널 앱**에서 실행해야 권한 창이 뜬다(IDE 내장 터미널이면 그 IDE에 권한이 붙는다).

### 3-3. 알려진 증상

| 증상(출력에 보이는 것) | 원인 | 해결 |
|---|---|---|
| `장치 점검 실패: 카메라: 웹캠을 열 수 없습니다` / OpenCV `not authorized to capture video` | 카메라 권한 없음, 또는 다른 앱이 웹캠 사용 | 시스템 설정 → 개인정보 보호 및 보안 → 카메라에서 터미널 앱을 켜고 **터미널을 완전히 종료 후 다시 연다**. 화상회의 앱·`--mockup-sim` 종료. 그래도 안 되면 `--camera 1` |
| OpenCV `can not spin main run loop from other thread` | 카메라를 메인 스레드가 아닌 곳에서 열었다 | `check_devices()`에서 카메라가 메인 스레드에서 열리는지 확인(`interview/test_interview.py::test_check_devices_opens_camera_on_calling_thread`). 이 구조를 바꾸지 않는다 |
| `웹캠에서 영상이 오지 않습니다` | 권한이 꺼져 있거나 첫 프레임이 늦다 | 위 권한 확인. 외장 카메라면 연결을 다시 |
| `마이크에서 소리가 들어오지 않습니다` | 마이크 권한 없음(맥은 무음을 보낸다), 권한 창이 뜬 동안 점검함, 음소거 | 시스템 설정 → 개인정보 보호 및 보안 → 마이크에서 터미널 켜기 → 터미널 재시작 → 다시 실행. 시스템 설정 → 사운드 → 입력에서 입력 레벨이 움직이는지 |
| `마이크를 찾을 수 없습니다` / `PortAudioError` | 입력 장치 없음·바뀜 | 시스템 설정 → 사운드 → 입력 장치 선택. 블루투스 헤드셋은 연결 후 다시 실행 |
| `No module named '_tkinter'` / `음성 모듈(local)을 불러올 수 없습니다: ... tkinter` | Homebrew Python에 tkinter가 없다(받아쓰기 모듈이 불러온다) | `brew install python-tk@3.11` |
| `음성 모듈(local)을 불러올 수 없습니다` (그 밖) | 최상위 `.venv`로 실행했거나 패키지 누락 | `$py`(음성 모듈 가상환경)로 실행. 누락 패키지는 `$py -m pip install -r Voice_Interview/requirements.txt` |
| `No Korean macOS voice installed` | 한국어 음성 없음 | 시스템 설정 → 손쉬운 사용 → 읽기 및 말하기 → 시스템 음성 → 음성 관리 → **Yuna** 받기. `say -v '?' \| grep ko_KR`로 확인 |
| `[음성] MeloTTS 실패, macOS 한국어 음성 사용` | MeloTTS 설치·실행 실패 | 면접은 계속되므로 급하지 않다. `Voice_Interview/runtime/melo.log` 확인. MeloTTS를 안 쓰려면 `Voice_Interview/.venv-tts`를 이름 바꿔 둔다(지우지 말고) |
| `장치 점검 실패: LLM: 로컬 LLM 런타임 또는 모델 파일을 찾을 수 없습니다` | `llama-server`가 `PATH`에 없거나 GGUF가 없다 | `Voice_Interview/scripts/prepare_assets.sh` 실행(이어 받기 된다). `which llama-server`가 비면 `brew install llama.cpp`. IDE에서 실행해 `PATH`에 `/opt/homebrew/bin`이 없으면 터미널에서 실행 |
| `로컬 LLM 시작 실패. runtime/server.log를 확인하세요.` | llama-server가 바로 꺼졌다 | `server.log` 끝부분을 본다. `unknown argument`·`invalid argument`면 아래 "옵션 불일치". 메모리 부족(`failed to allocate`)이면 다른 앱을 끄거나 `--llm-cpu` |
| `로컬 LLM 준비 시간이 초과되었거나 앱을 닫았습니다` | 첫 모델 로딩이 90초를 넘었다 | 한 번 더 실행(두 번째는 디스크 캐시로 빠르다). 계속되면 `server.log` |
| `server.log`에 `unknown argument: --no-ui` 등 | Homebrew llama.cpp 버전과 팀원 코드 옵션이 다르다 | 먼저 `brew upgrade llama.cpp`. 그래도면 `llm.py`의 해당 옵션만 **맥 분기**로 바꾼다(예: 맥에서는 `--no-webui`). Windows 인자는 그대로 |
| 받아쓰기가 아주 느리다(`받아쓰기 마무리` 수십 초) | 맥은 Whisper를 CPU로 돌린다 | 정상 범위인지 기록해 팀에 공유. 전원 연결, 다른 앱 종료. 모델 크기·기준을 임의로 바꾸지 않는다 |
| `SSL: CERTIFICATE_VERIFY_FAILED`(모델 받을 때) | python.org 설치판 Python의 인증서 미설치 | `/Applications/Python 3.11/Install Certificates.command` 실행, 또는 Homebrew Python으로 가상환경 다시 만들기 |
| `start_sim.sh`: `Install "reachy-mini[mujoco]" or set REACHY_SIM_PYTHON` | `mjpython`을 못 찾았다 | SDK 환경에 `pip install "reachy-mini[mujoco]"`. 그 환경의 `bin/mjpython` 경로를 `export REACHY_SIM_PYTHON=...` |
| `MuJoCo simulator is not ready on local port 8000` | 데몬이 안 떴거나 시뮬레이션이 아니다 | `Voice_Interview/runtime/sim.log` 확인. `lsof -i :8000`으로 다른 프로그램이 포트를 쓰는지. 실물 로봇 데몬이 떠 있으면 끈다 |
| MuJoCo 창이 안 뜬다 / `launch_passive requires that the Python script be run under mjpython` | 맥에서 `reachy-mini-daemon --sim`이나 일반 python으로 실행했다 | `start_sim.sh`(= `mjpython -m reachy_mini.daemon.app.main --sim --no-media ...`)로 띄운다. 창 없이 동작만 보려면 `--headless` |
| `Permission denied` (스크립트) | 실행 권한 없음 | `chmod +x Voice_Interview/scripts/*.sh` |
| `bad interpreter: /bin/bash^M` | 스크립트가 Windows 줄바꿈(CRLF)으로 저장됐다 | `sed -i '' $'s/\r$//' Voice_Interview/scripts/*.sh` 후 다시. 원인 커밋을 팀에 알린다 |
| `[이미지] 분석 속도가 ... fps로 낮아` | CPU 부족(Whisper·MediaPipe·시뮬레이터가 나눠 씀) | 숫자를 기록해 공유. 전원 연결·다른 앱 종료 |

### 3-4. 확인 안 된 지점 (맥 실기기 미검증)

맥 지원은 리눅스에서 `sys.platform`을 바꿔 시험했고, 실제 맥에서는 아직 돌려 보지 않았다. 증상이 여기에 해당하면 3-2의 개별 시험으로 확인한다.

1. `say`가 `--file-format=WAVE --data-format=LEI16@22050`으로 16비트 WAV를 만드는지. 안 되면 `tts.py`의 맥 분기 옵션만 고친다(통합 쪽은 16비트 WAV를 읽는다: `voice_local.py` `say()`).
2. `say -v '?'` 출력 형식에서 한국어 음성 이름을 읽는 정규식(`^(.+?)\s+ko_KR\b`)이 맞는지.
3. Homebrew llama.cpp가 `--no-ui --api-key -np -c -ngl` 옵션을 받는지(최신 소스 기준으로는 받는다).
4. MeloTTS(`setup_melo.sh`)가 맥에서 설치되는지(고정 커밋의 의존성). 선택 기능이다.
5. `start_sim.sh`로 MuJoCo 창이 뜨는지.

---

## 4. 코드를 고쳐야 할 때

1. **브랜치**: `Optimization`에서 새 브랜치를 만든다(예: `macfix/say-format`). `main`에 직접 커밋하지 않는다.
2. **분기 규칙**: 맥 전용 값은 `settings.py`의 상수(`MAC`, `VENV_PYTHON`, `NO_WINDOW`, `LLAMA_SERVER`, `WHISPER_DEVICE`) 옆에 두거나 `if MAC:`으로 감싼다. `melo_speak.py`는 별도 가상환경에서 스크립트로 돌아 `settings`를 못 불러오므로 그 안에서 `os.name`으로 판단한다.
3. **시험**: 고친 맥 분기를 `interview/test_mac.py`에 시험으로 추가한다(`monkeypatch`로 `MAC=True`, `subprocess.run`·`Popen`을 가짜로 바꿔 만든 명령을 확인하는 방식이 이미 있다). 그다음
   ```bash
   $py -m pytest -q Image_Recognition interview
   ```
   가 전부 통과해야 한다(현재 `118 passed`. 음성 모듈 패키지가 없는 가상환경이면 `117 passed, 1 skipped`).
4. **실기기 확인**: README 맥 파트의 해당 단계 명령을 다시 돌려 확인 항목을 체크한다.
5. **커밋 메시지**: 한국어로, 무엇이 맥에서 왜 안 됐고 어떻게 고쳤는지. 예: `macOS: say가 WAV를 만들지 않아 --file-format 옵션 수정`
6. **알리기**: 바꾼 파일, 원인, Windows에 영향이 없는 이유를 팀 채널에 공유하라고 사용자에게 안내한다. `Voice_Interview/`를 고쳤으면 음성 담당을 꼭 언급한다.

고치지 말고 팀에 넘길 것:
- 면접 흐름(`interview/flow.py`의 순서·문구), 피드백 기준값, 모션 각도, 프롬프트
- 장치 점검을 약하게 만드는 변경
- 운영체제와 무관한 버그(Windows에서도 나는지 먼저 확인하고, 그렇다면 통합 담당에게 보고)

---

## 5. 팀에 보고하는 양식

해결했든 못 했든 끝나면 사용자가 팀 채널에 올릴 수 있게 정리해 준다.

```
[macfix] 단계: 3-5 / macOS 15.x, M2 16GB / Python 3.11.x arm64 / 브랜치·커밋: Optimization abc1234
[증상] (터미널에 나온 오류 한두 줄)
[원인] (확인한 원인. 추정이면 "추정")
[조치] 환경: brew install python-tk@3.11 / 코드: (파일, 바꾼 내용, 커밋)
[확인] pytest 118 passed / README 3-5단계 확인 항목 통과·실패 목록
[남은 문제] (없으면 "없음")
```
