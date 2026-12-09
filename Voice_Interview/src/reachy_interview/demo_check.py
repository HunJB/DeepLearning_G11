"""Exercise local ASR, RAG, question generation and WAV output without live input."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import wave

from faster_whisper.audio import decode_audio

from .interview_demo import FIRST_QUESTION
from .llm import LocalLlm
from .rag import Search
from .melo_worker import MeloWorker
from .settings import ASSET_ROOT, MACOS
from .tts import MELO_ENTRYPOINT, SYSTEM_TTS, spoken_text, synthesize
from .live_stt import load_backend, WHISPER


DOCUMENTS = """컴퓨터 비전 인턴은 카메라 영상에서 객체를 찾는 모델을 개발합니다.
지원자는 모의면접 로봇에서 한국어 음성 인식과 GPU 추론을 담당했습니다.
기구 설계 인턴은 3D 프린터로 로봇 케이스를 제작합니다."""
ANSWER = "저는 면접 로봇 프로젝트에서 한국어 음성 인식을 맡았습니다. 음성 모델을 비교해서 전사 속도를 개선했습니다."


def main():
    parser = argparse.ArgumentParser()
    engines = (SYSTEM_TTS,) if MACOS else (SYSTEM_TTS, "MeloTTS")
    parser.add_argument("--tts", choices=engines, default=SYSTEM_TTS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu", action="store_true")
    options = parser.parse_args()
    llm = LocalLlm(cpu=options.cpu)
    melo = MeloWorker(ASSET_ROOT, MELO_ENTRYPOINT) if options.tts == "MeloTTS" else None

    def make_audio(text, path):
        if melo:
            melo.synthesize(spoken_text(text), path)
        else:
            synthesize(text, path, options.tts)

    try:
        with TemporaryDirectory(prefix="reachy_demo_check_") as temp:
            raw = Path(temp) / "answer.wav"
            make_audio(ANSWER, raw)
            decode, processor = load_backend(WHISPER, "small", "cpu" if options.cpu or MACOS else "cuda")
            start = perf_counter()
            transcript = decode(decode_audio(str(raw), sampling_rate=16000))
            asr_ms = round((perf_counter() - start) * 1000)
            assert transcript and "음성" in transcript, transcript
            search = Search()
            passages = search.retrieve(DOCUMENTS, transcript)
            assert passages and "음성 인식" in passages[0], passages
            llm.start()
            start = perf_counter()
            question = llm.question(FIRST_QUESTION, transcript, passages)
            llm_ms = round((perf_counter() - start) * 1000)
            assert question.endswith("?") or question.endswith("주세요."), question
            wav = options.output.resolve() if options.output else Path(temp) / "question.wav"
            start = perf_counter()
            make_audio(question, wav)
            tts_ms = round((perf_counter() - start) * 1000)
            with wave.open(str(wav), "rb") as sound:
                assert sound.getnframes() > 0
            print(json.dumps(dict(asr=processor, transcript=transcript, evidence=passages,
                                  question=question, asr_ms=asr_ms, llm_ms=llm_ms,
                                  tts_ms=tts_ms, tts=options.tts), ensure_ascii=False, indent=2))
    finally:
        if melo:
            melo.close()
        llm.close()


if __name__ == "__main__":
    main()
