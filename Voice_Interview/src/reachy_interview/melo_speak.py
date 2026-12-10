import sys
import os
import json
from contextlib import redirect_stdout
from pathlib import Path
from shutil import copytree

import unidic
import unidic_lite


def load_voice():
    os.environ.setdefault("USE_TF", "0")
    # Melo imports its Japanese front end even for Korean synthesis.
    # Use the installed lite dictionary through an ASCII Windows path.
    base = Path(os.environ["LOCALAPPDATA"]) if os.name == "nt" else Path.home() / "Library/Caches"  # macOS
    cache = base / "ReachyVoice"
    dictionary = cache / "unidic-lite"
    if not (dictionary / "sys.dic").is_file():
        copytree(unidic_lite.DICDIR, dictionary, dirs_exist_ok=True)
    unidic.DICDIR = str(dictionary)
    from melo.api import TTS
    from melo.text import korean
    from g2pkk import G2p

    # Keep the self-contained Korean binding separate from Japanese MeCab on Windows.
    ko_path = cache / "mecab-ko"
    sys.path.insert(0, str(ko_path))
    try:
        from mecab import MeCab
    finally:
        sys.path.remove(str(ko_path))

    class KoreanG2p(G2p):
        def check_mecab(self):
            pass

        def get_mecab(self):
            return MeCab()

    korean.g2p_kr = KoreanG2p()
    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    return TTS(language="KR", device="cpu")


def speak(model, text, path):
    model.tts_to_file(text, model.hps.data.spk2id["KR"], path, quiet=True)


def main():
    if sys.argv[1:] != ["--worker"]:
        speak(load_voice(), Path(sys.argv[1]).read_text(encoding="utf-8"), sys.argv[2])
        return

    with redirect_stdout(sys.stderr):
        model = load_voice()
    print(json.dumps({"status": "ready"}), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with redirect_stdout(sys.stderr):
                speak(model, request["text"], request["path"])
            response = {"status": "ok"}
        except Exception as exc:
            response = {"status": "error", "message": str(exc)}
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
