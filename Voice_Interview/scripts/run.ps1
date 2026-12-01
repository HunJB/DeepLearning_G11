param(
    [switch]$Simulation,
    [switch]$LlmCpu
)
$ErrorActionPreference = 'Stop'
$voiceRoot = Split-Path -Parent $PSScriptRoot
if (!$env:REACHY_VOICE_HOME) { $env:REACHY_VOICE_HOME = $voiceRoot }
$env:PYTHONPATH = Join-Path $voiceRoot 'src'
$env:PYTHONUTF8 = '1'
$python = Join-Path $env:REACHY_VOICE_HOME '.venv/Scripts/python.exe'
if (!(Test-Path -LiteralPath $python)) { throw 'Create the voice virtual environment first. See Voice_Interview/README.md.' }
if ($Simulation) { & (Join-Path $PSScriptRoot 'start_sim.ps1') }
$options = @()
if ($LlmCpu) { $options += '--llm-cpu' }
& $python -m reachy_interview.interview_demo @options
exit $LASTEXITCODE
