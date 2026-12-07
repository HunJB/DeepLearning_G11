# DeepLearning G11 — Reachy Mini 면접 로봇

자소서·채용공고로 질문을 만들고, 음성으로 면접을 진행하고, 답변 내용에 따라 감정 모션으로 반응하고,
끝나면 말하기·시선·자세를 묶어 코치로서 피드백하는 면접 연습 로봇.

| 위치 | 역할 | 담당 |
|---|---|---|
| `main.py` | **실행 진입점**. 장치 점검 후 면접 흐름을 돌린다 | 통합 |
| `interview/` | **통합 모듈**: 면접 흐름과 LLM·음성·모션·이미지 연동부 | 통합 |
| `Image_Recognition/` | 웹캠으로 정면 비율·자세 측정, 캘리브레이션, 복장 점검 사진 ([안내](Image_Recognition/README.md)) | 이미지 |
| `Voice_Interview/` | 음성 입력, 로컬 질문 생성과 문서 검색, 음성 출력, MuJoCo 모션 ([안내](Voice_Interview/README.md)). 통합 흐름에는 `--voice local`(`interview/voice_local.py`)로 연결했다 | 음성 |

## 설치

```bash
python -m venv .venv
```

- Windows(PowerShell): `.venv\Scripts\Activate.ps1`
- macOS·Linux: `source .venv/bin/activate`

```bash
pip install -r Image_Recognition/requirements.txt
```

통합 모듈 자체는 표준 라이브러리만 쓴다. LLM·음성 모듈을 연결하면 그 패키지를 더 설치한다.

## 실행

레포 최상위에서 실행한다. 자소서는 UTF-8 텍스트 파일(100자 이상), 채용공고는 선택이다.

웹캠·로봇 없이 흐름만 확인(로봇 말은 화면에 찍히고, 답변은 키보드로 쳐서 Enter):

```bash
python main.py --resume 자소서.txt --job 채용공고.txt --no-vision
```

웹캠으로 시선·자세까지 측정:

```bash
python main.py --resume 자소서.txt --job 채용공고.txt
```

음성 모듈(마이크 답변·Whisper 받아쓰기·MeloTTS)로 실행하기. **Windows**에서 음성 모듈의 가상환경을 쓴다
([Voice_Interview/README.md](Voice_Interview/README.md)의 설치를 먼저 마친다). 같은 환경에 이미지 모듈 패키지도 한 번 설치한다.
PowerShell, 레포 최상위에서:

```powershell
$py = "Voice_Interview\.venv\Scripts\python.exe"   # 기존 환경을 쓰면 $env:REACHY_VOICE_HOME 아래의 .venv
& $py -m pip install -r Image_Recognition\requirements.txt
$env:PYTHONUTF8 = '1'
& $py main.py --resume 자소서.txt --job 채용공고.txt --voice local
```

- 장치 점검 때 Whisper small(GPU가 있으면 GPU, 없으면 CPU)과 TTS를 미리 불러온다. 처음에는 시간이 걸린다.
- 로봇이 말을 마치면 마이크가 열린다. 답변을 말하고 **Enter**로 끝낸다(로봇 말소리는 녹음하지 않는다).
- 녹음하면서 25초 단위로 받아쓰고, Enter 뒤에는 남은 부분만 받아쓴다(`[음성] 받아쓰기 마무리 N초` 로그).
- 말하다 잠깐 멈추면(0.7초) 맞장구 끄덕임, 5초 넘게 말이 없으면 안테나(소리 크기로 판단, 초깃값).
- TTS는 MeloTTS 환경(`.venv-tts`)이 있으면 MeloTTS, 실패하거나 없으면 Windows 한국어 음성.

Reachy Mini 시뮬레이터에 모션까지 보내기(다른 터미널에서 `reachy-mini-daemon --sim`을 먼저 띄운다. `--mockup-sim`은 웹캠을 차지하므로 쓰지 않는다):

```bash
python main.py --resume 자소서.txt --job 채용공고.txt --motion reachy
```

| 옵션 | 뜻 | 지금 고를 수 있는 값 |
|---|---|---|
| `--llm` | 쓸 LLM | `mock`(모의 LLM, 기본) |
| `--voice` | 쓸 음성 모듈 | `console`(화면 출력·키보드 입력, 기본), `local`(음성 모듈: 마이크·Whisper·MeloTTS. 아래 "음성 모듈로 실행") |
| `--motion` | 모션 백엔드 | `none`(화면에 모션 이름만, 기본), `reachy`(데몬 `--daemon-url`, 기본 `http://127.0.0.1:8000`) |
| `--no-vision` | 웹캠 없이 진행 | 캘리브레이션·복장 점검을 건너뛰고 시선·자세 지표 없이 피드백 |
| `--out` | 리포트 폴더 | 기본 `sessions/` |

- 답변은 **Enter**로 끝낸다. 3분이 지나면 "답변 정리해 주시겠어요?" 안내 후 30초 뒤 자동으로 끝난다.
- **q**+Enter로 언제든 면접을 끝낸다(로봇은 기본 자세로 돌아가고 카메라·마이크를 놓는다).
- 시작 전에 카메라·마이크·로봇 데몬·LLM을 점검하고, 하나라도 실패하면 원인을 보여 주고 시작하지 않는다.
- 끝나면 `sessions/interview_날짜_시각/`에 `report.txt`(텍스트 리포트)와 `result.json`(피드백 입력값)을 저장한다.
  **받아쓰기가 들어 있으니 다른 곳에 올리지 않는다.** `sessions/`는 `.gitignore`로 레포에 올라가지 않는다. 영상·사진·음성은 저장하지 않는다.

## 면접 흐름 (`interview/flow.py`, 기획안 MVP 사용자 흐름)

| 단계 | 로봇이 하는 일 | 모션 |
|---|---|---|
| 준비 | 질문 3개를 미리 만든다(실패하면 기본 질문 3개) | think → greet |
| 캘리브레이션 | 카운트다운 → 5초 측정 → 실패하면 이유에 맞는 안내(가만히/가까이/정면에) 후 1회 재측정(자세만 실패하면 자세 분석만 끔) | nod |
| 복장 점검 | 웹캠 사진 한 장 → LLM → 안내 | praise / concern |
| 면접(면접관) | 질문 → 답변(녹음·시선·자세 측정, VAD 맞장구) → 분석 → 감정 반응 → 꼬리질문 1회 | attention → (nod 맞장구) → think → 공감 nod slow / 흥미 praise / 의아 think |
| 마지막 질문 | "궁금한 점 있으세요?"에 답한다 | attention, think |
| 면접 종료 | "수고하셨습니다." → 코치로 전환 | nod slow |
| 종합 피드백(코치) | 항목별 칭찬·아쉬움 + 리포트 저장 | praise / concern |
| 자유 질의 | 최대 2회 | attention, think |
| 종료 인사 | | greet |

예외 처리(기획안 P0·P1): LLM 실패 시 1회 재시도 후 대체값, 감정 라벨이 4개 값이 아니면 중립,
"다시 말씀해 주시겠어요?"면 질문 다시 읽기(1회), "모르겠습니다, 넘어갈게요"면 꼬리질문 없이 다음 질문,
답변이 3초 미만이거나 비면 "조금 더 말씀해 주시겠어요?"(1회), TTS 중에는 녹음하지 않음,
모션은 별도 스레드(실패해도 대화 계속, 맞장구는 다른 모션 중이면 버림).
카메라 분석이 10 fps보다 느리거나 웹캠이 끊기면 `[이미지]` 로그로 알리고 면접은 계속한다(끊긴 뒤 시선·자세 지표는 없음).

## 모듈 연결하기

통합 흐름은 아래 인터페이스만 부른다. 각 담당은 인터페이스를 구현해 등록하면 되고, `flow.py`는 고치지 않는다.

### LLM (`interview/llm.py`) — 아직 정하지 않음

`LLM` 인터페이스의 메서드 7개를 구현해 `LLMS`에 등록한다(예: `"gemini": GeminiLLM`). 그러면 `--llm gemini`로 쓸 수 있다.

| 메서드 | 쓰는 단계 | 돌려줄 값 |
|---|---|---|
| `check()` | 장치 점검 | 문제가 없으면 `None`, 있으면 원인 문자열 |
| `generate_questions(resume, job, n)` | 준비 | 질문 n개 |
| `analyze_answer(question, recording, context)` | 답변마다 | `transcript`, `filler_count`, `fillers`, `tone_notes`, `emotion`(공감/흥미/의아/중립), `intent`(answer/repeat/skip), `follow_up` |
| `check_outfit(jpeg)` | 복장 점검 | `{"ok", "comment"}` |
| `answer_candidate(recording, context)` | 마지막 질문 | 로봇이 말할 답 |
| `feedback(report)` | 종합 피드백 | `{"items": [{"text", "tone": praise/concern}], "report"}` |
| `free_answer(recording, context)` | 자유 질의 | `{"answer", "end"}` |

- `recording`에는 오디오(`audio`, WAV 바이트)와 음성 모듈의 받아쓰기(`transcript`) 중 있는 것이 들어온다. Gemini처럼 오디오를 직접 받는 LLM이면 `audio`를, 텍스트 LLM이면 `transcript`를 쓴다.
- `context["persona"]`는 면접 중 `interviewer`, 종료 멘트 뒤 `coach`다. 프롬프트 말투를 여기에 맞춘다.
- `report`의 값 중 `None`은 측정하지 못한 것이다. 프롬프트에서 언급하지 않게 한다. 카메라 측정은 `report["vision_text"]`에 한국어 글로도 들어 있다.
- 재시도·응답 검사·대체값은 `SafeLLM`이 처리하므로, 구현은 정상 응답만 신경 쓰면 된다. 발화 속도(분당 음절)는 통합 쪽이 받아쓰기로 계산한다.

### 음성 (`interview/voice.py`) — 연결함(`--voice local`)

`Voice` 인터페이스를 구현해 `VOICES`에 등록한다. 음성 담당의 `Voice_Interview/`는 `interview/voice_local.py`의 `LocalVoice`로
감싸 `local`로 등록했다(`Voice_Interview` 코드는 고치지 않고 `load_backend`·`transcribe`·`MeloWorker`·`synthesize`를 그대로 쓴다).
음성 모듈 쪽 함수 이름·인자를 바꾸면 `voice_local.py`도 맞춰야 한다.

| 메서드 | 할 일 |
|---|---|
| `check()` | 마이크·스피커 점검. 문제가 없으면 `None` |
| `say(text)` | TTS. **재생이 끝날 때까지 기다린다** |
| `start_recording(on_pause, on_long_silence)` | 녹음 시작(바로 돌아온다). VAD로 짧은 멈춤이면 `on_pause()`, 긴 침묵이면 `on_long_silence()`를 부른다(맞장구 모션) |
| `pause_recording()` / `resume_recording()` | 3분 초과 안내 멘트 동안 녹음을 멈췄다 잇는다 |
| `stop_recording()` | `Recording(duration_s, audio, transcript)`을 돌려준다. 받아쓰기는 군말을 지우지 않는다 |
| `close()` | 장치를 놓는다 |

### 모션 (`interview/motion.py`) — 모션 담당이 다듬기

모션 ID 7종(`greet`, `attention`, `nod`, `antenna_wiggle`, `think`, `praise`, `concern`)은 기획안 모션 시나리오 표와 같다.
`--motion reachy`는 데몬의 `/api/move/goto`로 `KEYFRAMES`의 자세를 차례로 보낸다. **각도는 흐름 확인용 임시값**이라, 실제 동작은 모션 담당이 `KEYFRAMES`(또는 `ReachyMotion.play`)를 바꿔 정한다.

### 이미지 (`interview/image.py`)

`Image_Recognition/vision.py`의 `Vision`을 그대로 쓴다. 사용법과 지표는 [Image_Recognition/README.md](Image_Recognition/README.md) 9장.

## 테스트

레포 최상위에서(웹캠·마이크·로봇 불필요):

```bash
python -m pytest -q Image_Recognition interview
```

**기대 결과**: `96 passed`(통합 24 + 이미지 72).
음성 모듈 시험은 음성 모듈의 가상환경에서 따로 돌린다([Voice_Interview/README.md](Voice_Interview/README.md)). 통합 시험은 가짜 음성·카메라·로봇·모의 LLM으로 면접 전체 흐름과 예외 처리를 확인한다.

## 남은 일

- LLM 결정 후 어댑터 구현(`interview/llm.py`). 음성 모듈의 로컬 Qwen(`Voice_Interview/.../llm.py`)을 쓰기로 하면 그것을 감싸 등록한다
- `--voice local`을 실제 마이크로 시험(Windows, 음성 담당과 함께): VAD 문턱(소리 크기)·받아쓰기 마무리 시간 확인
- 모션 동작 확정(`KEYFRAMES`), 시뮬레이터에서 실제로 보내 보기(지금은 요청 형식만 시험)
- 시연 노트북에서 전체 실행(음성·LLM·시뮬레이터·웹캠을 함께 돌릴 때의 속도)
- 화면 UI: 지금은 콘솔(Enter·q)이다. 자소서 붙여넣기 화면 등이 필요하면 `main.py` 앞단에 붙인다
