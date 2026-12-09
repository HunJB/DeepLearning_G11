import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from reachy_interview import llm, tts


class MacRuntimeTests(TestCase):
    def test_system_speech_uses_korean_voice_and_pcm_wav(self):
        commands = []

        def speech(command):
            commands.append(command)
            if command[1:3] == ["-v", "?"]:
                return "Samantha    en_US # Hello\nYuna (Enhanced)   ko_KR # 안녕하세요\n"
            if command[0].endswith("/say"):
                self.assertEqual(Path(command[command.index("-f") + 1]).read_text(encoding="utf-8"), "지피유 테스트")

        with TemporaryDirectory() as directory:
            output = Path(directory) / "out.wav"
            with (
                patch.dict(os.environ, {"REACHY_MAC_VOICE": ""}),
                patch.object(tts, "MACOS", True),
                patch.object(tts, "run_speech", side_effect=speech),
            ):
                tts.synthesize("GPU 테스트", output, "macOS 한국어")
            self.assertEqual(commands[1][:3], ["/usr/bin/say", "-v", "Yuna (Enhanced)"])
            self.assertEqual(commands[2][:5], ["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16"])
            self.assertEqual(commands[2][-1], str(output))

    def test_missing_korean_voice_fails_with_installation_hint(self):
        with patch.dict(os.environ, {"REACHY_MAC_VOICE": ""}), patch.object(tts, "run_speech", return_value=""):
            with self.assertRaisesRegex(RuntimeError, "한국어 음성"):
                tts.mac_voice()

    def test_macos_llama_uses_portable_binary_without_vulkan_override(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            model_dir = root / "llm"
            model_dir.mkdir()
            (model_dir / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf").touch()
            executable = root / "llama/llama-server"
            executable.parent.mkdir()
            executable.touch()
            with (
                patch.multiple(llm, MODEL_ROOT=root, RUNTIME_ROOT=root, WINDOWS=False, PROCESS_FLAGS=0),
                patch.object(llm.subprocess, "Popen") as spawn,
                patch.object(llm.LocalLlm, "request", return_value={"status": "ok"}),
            ):
                spawn.return_value.poll.return_value = None
                llm.LocalLlm().start()
        command = spawn.call_args.args[0]
        self.assertEqual(command[0], str(executable))
        self.assertEqual(command[command.index("-ngl") + 1], "99")
        self.assertNotIn("--device", command)
        self.assertEqual(spawn.call_args.kwargs["creationflags"], 0)
