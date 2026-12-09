"""면접 로봇 실행 (기획안 5절: 단일 Python 프로세스)

  python main.py --resume 자소서.txt [--job 채용공고.txt] [--llm mock] [--voice console] [--motion none|reachy] [--no-vision]

흐름은 interview/flow.py, 각 모듈 연결은 interview/ 아래 파일에 있다.
  - LLM   : --llm qwen이면 음성 모듈의 로컬 Qwen(Windows, --llm-cpu로 CPU). mock이면 모의 LLM(낱말 규칙)
  - 음성   : --voice local이면 Voice_Interview(마이크·Whisper·MeloTTS, Windows). console이면 화면 출력·키보드 입력
  - 모션   : --motion reachy면 Reachy Mini 데몬(시뮬레이터 포함)에 연결한다. none이면 화면에 모션 이름만 찍는다
  - 이미지 : Image_Recognition/vision.py. --no-vision이면 웹캠 없이 진행한다(시선·자세 지표 없음)
Enter로 답변을 끝내고, q+Enter로 언제든 면접을 끝낸다.
"""
import argparse
import sys
from pathlib import Path

from interview.flow import Interview, check_devices
from interview.image import create_vision
from interview.keys import Keyboard
from interview.llm import LLMS, SafeLLM, create_llm
from interview.motion import MotionPlayer, create_motion
from interview.voice import VOICES, create_voice

MIN_RESUME_CHARS = 100  # 자소서가 이보다 짧으면 질문을 만들 재료가 부족하다(기획안 P1)


def read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise SystemExit(f"파일을 읽을 수 없습니다: {path} ({exc})")


def main():
    ap = argparse.ArgumentParser(description="Reachy Mini 면접 로봇")
    ap.add_argument("--resume", required=True, help="자소서 텍스트 파일(UTF-8)")
    ap.add_argument("--job", help="채용공고 텍스트 파일(UTF-8). 없으면 자소서만으로 질문을 만든다")
    ap.add_argument("--llm", default="mock", choices=sorted(LLMS))
    ap.add_argument("--llm-cpu", action="store_true", help="--llm qwen을 GPU 없이 CPU로 돌린다")
    ap.add_argument("--voice", default="console", choices=sorted(VOICES))
    ap.add_argument("--stt-cpu", action="store_true", help="--voice local의 Whisper를 CPU로 돌린다")
    ap.add_argument("--motion", default="none", choices=["none", "reachy"])
    ap.add_argument("--daemon-url", default="http://127.0.0.1:8000", help="Reachy Mini 데몬 주소")
    ap.add_argument("--no-vision", action="store_true", help="웹캠 없이 진행(시선·자세 지표 없음)")
    ap.add_argument("--camera", type=int, default=0, help="웹캠 번호")
    ap.add_argument("--out", default="sessions", help="리포트를 저장할 폴더(레포에 올라가지 않는다)")
    args = ap.parse_args()

    # 1. 사전 입력
    resume = read_text(args.resume)
    if len(resume) < MIN_RESUME_CHARS:
        raise SystemExit(f"자소서가 너무 짧습니다({len(resume)}자). {MIN_RESUME_CHARS}자 이상 넣어 주세요.")
    job = read_text(args.job) if args.job else ""
    if not job:
        print("채용공고가 없어 자소서만으로 질문을 만듭니다.")

    keys = Keyboard()
    try:
        llm = SafeLLM(create_llm(args.llm, cpu=args.llm_cpu))
    except ImportError as exc:  # --llm qwen을 음성 모듈 가상환경이 아닌 곳에서 실행했다
        raise SystemExit(f"LLM({args.llm})을 불러올 수 없습니다: {exc}\n"
                         "Voice_Interview/README.md대로 설치한 가상환경의 python으로 실행해 주세요.")
    try:
        voice = create_voice(args.voice, keys, stt_device="cpu" if args.stt_cpu else "auto")
    except (ImportError, OSError) as exc:  # --voice local을 음성 모듈 환경이 아닌 곳에서 실행했다(OSError: PortAudio 없음)
        raise SystemExit(f"음성 모듈({args.voice})을 불러올 수 없습니다: {exc}\n"
                         "Voice_Interview/README.md대로 설치한 가상환경의 python으로 실행해 주세요.")
    vision = create_vision(not args.no_vision, args.camera)
    motion = MotionPlayer(create_motion(args.motion, args.daemon_url))

    # 시작 전 장치 점검: 하나라도 실패하면 원인을 보여 주고 시작하지 않는다
    problems = None
    try:
        problems = check_devices(llm, voice, vision, motion)
    finally:
        if problems != []:  # 점검 실패 또는 점검 중 Ctrl+C: 켜 둔 것을 끈다(로컬 LLM 서버가 남지 않게 LLM부터)
            llm.close()
            motion.close()
            vision.stop()
            voice.close()
    if problems:
        print("장치 점검 실패:\n" + "\n".join(f"  - {p}" for p in problems))
        sys.exit(1)

    interview = Interview(llm, voice, vision, motion, keys, resume, job, out_dir=args.out)
    interview.run()
    if interview.report_path:
        print(f"리포트: {interview.report_path}")


if __name__ == "__main__":
    main()
