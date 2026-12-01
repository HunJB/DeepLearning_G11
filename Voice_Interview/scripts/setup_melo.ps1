$ErrorActionPreference = 'Stop'
$voiceRoot = Split-Path -Parent $PSScriptRoot
if (!$env:REACHY_VOICE_HOME) { $env:REACHY_VOICE_HOME = $voiceRoot }
$ttsEnv = Join-Path $env:REACHY_VOICE_HOME '.venv-tts'
$python = Join-Path $ttsEnv 'Scripts/python.exe'
if (!(Test-Path -LiteralPath $python)) {
    py -3.11 -m venv $ttsEnv
    if ($LASTEXITCODE) { throw 'Could not create the MeloTTS environment.' }
    & $python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE) { throw 'CPU PyTorch installation failed.' }
}
& $python -m pip install 'git+https://github.com/myshell-ai/MeloTTS.git@209145371cff8fc3bd60d7be902ea69cbdb7965a'
if ($LASTEXITCODE) { throw 'MeloTTS installation failed.' }
$mecab = Join-Path $env:LOCALAPPDATA 'ReachyVoice/mecab-ko'
& $python -m pip install --target $mecab --only-binary=:all: 'python-mecab-ko==1.3.7'
if ($LASTEXITCODE) { throw 'Korean MeCab installation failed.' }

$entry = Join-Path $voiceRoot 'src/reachy_interview/melo_speak.py'
$runtime = Join-Path $env:REACHY_VOICE_HOME 'runtime'
New-Item -ItemType Directory -Force -Path $runtime | Out-Null
$text = Join-Path $runtime 'melo-warmup.txt'
[IO.File]::WriteAllText($text, "안녕하세요.", [Text.UTF8Encoding]::new($false))
& $python $entry $text (Join-Path $runtime 'melo-warmup.wav')
if ($LASTEXITCODE) { throw 'MeloTTS warm-up failed.' }
