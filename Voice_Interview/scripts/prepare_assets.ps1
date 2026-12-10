$ErrorActionPreference = 'Stop'
$voiceRoot = Split-Path -Parent $PSScriptRoot
if (!$env:REACHY_VOICE_HOME) { $env:REACHY_VOICE_HOME = $voiceRoot }
$base = $env:REACHY_VOICE_HOME
$python = Join-Path $base '.venv/Scripts/python.exe'
if (!(Test-Path -LiteralPath $python)) { throw 'Set up the voice virtual environment first.' }

& $python (Join-Path $PSScriptRoot 'fetch_llm.py')
if ($LASTEXITCODE) { throw 'The GGUF download did not complete. Run again to resume.' }

$runtime = Join-Path $base 'runtime'
$llama = Join-Path $runtime 'llama'
if (!(Get-ChildItem -LiteralPath $llama -Filter 'llama-server.exe' -File -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1)) {
    New-Item -ItemType Directory -Force -Path $runtime | Out-Null
    $archive = Join-Path $runtime 'llama-vulkan.zip'
    $url = 'https://github.com/ggml-org/llama.cpp/releases/download/b12844/llama-b12844-bin-win-vulkan-x64.zip'
    Invoke-WebRequest -Uri $url -OutFile $archive
    Expand-Archive -LiteralPath $archive -DestinationPath $llama -Force
}

& $python -c "import sys; from huggingface_hub import snapshot_download; snapshot_download('intfloat/multilingual-e5-small', local_dir=sys.argv[1], allow_patterns=['*.json','model.safetensors','sentencepiece.bpe.model'])" (Join-Path $base 'models/e5')
if ($LASTEXITCODE) { throw 'E5 download failed.' }
& $python -c "from faster_whisper.utils import download_model; download_model('small')"
if ($LASTEXITCODE) { throw 'Whisper download failed.' }
