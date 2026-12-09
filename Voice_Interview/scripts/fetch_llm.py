"""Download the pinned Ollama registry GGUF for the local llama.cpp demo."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import file_digest
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(os.environ.get("REACHY_VOICE_HOME", Path(__file__).resolve().parents[1])).resolve()
DEST = ROOT / "models/llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
PARTS = ROOT / "runtime/llm-download"
SIZE = 2497280480
CHUNK = 8 * 1024 * 1024
DIGEST = "85e4a5b7b8ef0e48af0e8658f5aaab9c2324c76c1641493f4d1e25fce54b18b9"
URL = "https://registry.ollama.ai/v2/library/qwen3/blobs/sha256:" + DIGEST


def download(start):
    end = min(start + CHUNK, SIZE) - 1
    part = PARTS / str(start)
    if not part.exists() or part.stat().st_size != end - start + 1:
        result = subprocess.run(
            ["curl.exe" if sys.platform == "win32" else "curl",
             "-fLsS", "--retry", "2", "--retry-all-errors", "--max-time", "65",
             "-r", f"{start}-{end}", "-o", str(part), "-w", "%{http_code}", URL],
            capture_output=True, text=True,
        )
        if result.returncode or result.stdout != "206" or part.stat().st_size != end - start + 1:
            raise RuntimeError(f"Download failed for bytes {start}-{end}: {result.stderr}")
    return part


def main():
    if DEST.is_file():
        print(DEST)
        return
    PARTS.mkdir(parents=True, exist_ok=True)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    starts = list(range(0, SIZE, CHUNK))
    with ThreadPoolExecutor(max_workers=24) as pool:
        for i, result in enumerate(as_completed(pool.submit(download, start) for start in starts), 1):
            result.result()
            if i % 12 == 0 or i == len(starts):
                print(f"Qwen weights: {i}/{len(starts)} chunks", flush=True)
    complete = PARTS / "complete.gguf"
    with complete.open("wb") as output:
        for start in starts:
            with (PARTS / str(start)).open("rb") as source:
                shutil.copyfileobj(source, output)
    with complete.open("rb") as output:
        digest = file_digest(output, "sha256").hexdigest()
    if digest != DIGEST:
        complete.unlink()
        for start in starts:
            (PARTS / str(start)).unlink()
        raise RuntimeError("Qwen model SHA-256 mismatch. Invalid download parts were cleared; run again.")
    if not DEST.exists():
        complete.replace(DEST)
    else:
        complete.unlink()
    for start in starts:
        (PARTS / str(start)).unlink()
    print(DEST)


if __name__ == "__main__":
    main()
