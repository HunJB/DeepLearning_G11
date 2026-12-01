from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from .settings import ASSET_ROOT, SCRIPT_ROOT


MELO_ENTRYPOINT = Path(__file__).with_name("melo_speak.py")


def spoken_text(question):
    for label, reading in {"GPU": "지피유", "CPU": "씨피유", "API": "에이피아이",
                           "LLM": "엘엘엠", "STT": "에스티티", "TTS": "티티에스"}.items():
        question = re.sub(rf"(?<![A-Za-z]){label}(?![A-Za-z])", reading, question, flags=re.I)
    digits = "영일이삼사오육칠팔구"

    def percent(match):
        whole, dot, fraction = match[1].partition(".")
        integer = int(whole)
        if integer >= 10000:
            return match[1] + " 퍼센트"
        words = []
        for place, unit in ((1000, "천"), (100, "백"), (10, "십"), (1, "")):
            digit, integer = divmod(integer, place)
            if digit:
                words.append(("" if digit == 1 and unit else digits[digit]) + unit)
        number = "".join(words) or digits[0]
        if dot:
            number += " 점 " + " ".join(digits[int(digit)] for digit in fraction)
        return number + " 퍼센트"

    return re.sub(r"(?<![\d,.])(\d{1,8}(?:\.\d+)?)\s*%", percent, question)


def synthesize(text, path, engine):
    with TemporaryDirectory(prefix="reachy_tts_") as temp:
        content = Path(temp) / "text.txt"
        content.write_text(spoken_text(text), encoding="utf-8")
        if engine == "MeloTTS":
            command = [str(ASSET_ROOT / ".venv-tts/Scripts/python.exe"), str(MELO_ENTRYPOINT)]
        else:
            command = ["powershell.exe", "-NoProfile", "-File", str(SCRIPT_ROOT / "speak.ps1")]
        command.extend((str(content), str(path)))
        result = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=75,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:
            raise RuntimeError((result.stderr or result.stdout).strip()[-650:])
