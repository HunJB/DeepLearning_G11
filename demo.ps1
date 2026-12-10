#Requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory, Position = 0)]
    [ValidateSet('Install', 'Verify', 'Demo')]
    [string]$Action,
    [switch]$Cpu,
    [switch]$SkipMelo,
    [switch]$NoSimulation,
    [switch]$NoVision,
    [ValidateRange(0, 2147483647)]
    [int]$Camera = 0
)

$ErrorActionPreference = 'Stop'
if (!$IsWindows) { throw 'This demo package requires Windows.' }

$repoRoot = $PSScriptRoot
$voiceRoot = Join-Path $repoRoot 'Voice_Interview'
$voiceHome = if ($env:REACHY_VOICE_HOME) {
    [IO.Path]::GetFullPath($env:REACHY_VOICE_HOME, (Get-Location).ProviderPath)
} else {
    $voiceRoot
}
$voicePython = Join-Path $voiceHome '.venv/Scripts/python.exe'
$simHome = if ($env:REACHY_SIM_HOME) {
    [IO.Path]::GetFullPath($env:REACHY_SIM_HOME, (Get-Location).ProviderPath)
} else {
    Join-Path $env:LOCALAPPDATA 'ReachyG11/.venv-sim'
}
$simPython = Join-Path $simHome 'Scripts/python.exe'
$meloPython = Join-Path $voiceHome '.venv-tts/Scripts/python.exe'
$voiceScripts = Join-Path $voiceRoot 'scripts'

function Invoke-Checked {
    param([string]$Step, [string]$Exe, [string[]]$CommandArgs)
    Write-Host "== $Step =="
    & $Exe @CommandArgs
    if ($LASTEXITCODE -ne 0) { throw "$Step failed (exit $LASTEXITCODE)." }
}

function Install-Environment {
    param([string]$Path, [string]$Python)
    if (!(Test-Path -LiteralPath $Python -PathType Leaf)) {
        Invoke-Checked 'Create Python 3.11 environment' 'py' @('-3.11', '-m', 'venv', $Path)
    }
    Invoke-Checked 'Check Python version' $Python @('-c', 'import sys; assert sys.version_info[:2] == (3, 11), sys.version')
}

function Start-DemoSimulator {
    if (!$env:REACHY_SIM_DAEMON) {
        $env:REACHY_SIM_DAEMON = Join-Path $simHome 'Scripts/reachy-mini-daemon.exe'
    }
    & (Join-Path $voiceScripts 'start_sim.ps1')
}

$previousEnvironment = @{}
foreach ($name in ('REACHY_VOICE_HOME', 'PYTHONPATH', 'PYTHONUTF8', 'REACHY_SIM_DAEMON')) {
    $previousEnvironment[$name] = [Environment]::GetEnvironmentVariable($name)
}
Push-Location -LiteralPath $repoRoot
try {
    $env:REACHY_VOICE_HOME = $voiceHome
    $env:PYTHONPATH = Join-Path $voiceRoot 'src'
    $env:PYTHONUTF8 = '1'
    if (!$NoSimulation -and ($Action -eq 'Install' -or !$env:REACHY_SIM_DAEMON) -and
        $simHome -match '[^\x00-\x7F]') {
        throw 'MuJoCo needs an ASCII SDK path on Windows. Set REACHY_SIM_HOME to a writable ASCII path.'
    }
    if ($Action -eq 'Install') {
        if (!(Get-Command py -ErrorAction SilentlyContinue)) {
            throw 'Install Python 3.11 for Windows with the Python launcher (py), then retry.'
        }
        if (!$SkipMelo -and !(Get-Command git -ErrorAction SilentlyContinue)) {
            throw 'Install Git for Windows for MeloTTS, or use -SkipMelo for Windows speech.'
        }
        Install-Environment (Split-Path (Split-Path $voicePython)) $voicePython
        $torchIndex = if ($Cpu) { 'cpu' } else { 'cu128' }
        Invoke-Checked 'Install PyTorch' $voicePython @(
            '-m', 'pip', 'install', "torch==2.11.0+$torchIndex",
            '--index-url', "https://download.pytorch.org/whl/$torchIndex"
        )
        Invoke-Checked 'Install voice and vision dependencies' $voicePython @(
            '-m', 'pip', 'install', '-r', (Join-Path $voiceRoot 'requirements.txt'),
            '-r', (Join-Path $repoRoot 'Image_Recognition/requirements.txt')
        )
        Invoke-Checked 'Check dependency compatibility' $voicePython @('-m', 'pip', 'check')
        & (Join-Path $voiceScripts 'prepare_assets.ps1')
        if (!$SkipMelo) {
            & (Join-Path $voiceScripts 'setup_melo.ps1')
        }
        if (!$NoSimulation) {
            Install-Environment $simHome $simPython
            Invoke-Checked 'Install Reachy Mini SDK and MuJoCo' $simPython @(
                '-m', 'pip', 'install', 'reachy-mini[mujoco]==1.15.1'
            )
        }
        Write-Host 'Installation complete. Run .\demo.ps1 Verify before the live demo.'
        return
    }

    if (!(Test-Path -LiteralPath $voicePython -PathType Leaf)) {
        throw 'Run .\demo.ps1 Install first.'
    }
    if ($Action -eq 'Verify') {
        Invoke-Checked 'Check dependency compatibility' $voicePython @('-m', 'pip', 'check')
        Invoke-Checked 'Run integration and vision tests' $voicePython @('-m', 'pytest', '-q', 'interview', 'Image_Recognition')
        Invoke-Checked 'Run voice tests' $voicePython @('-m', 'unittest', 'discover', '-s', 'Voice_Interview/tests')
        $visionCheck = @'
import sys

import numpy as np

sys.path.insert(0, "Image_Recognition")
from face_tracker import FaceTracker
from pose_tracker import PoseTracker

frame = np.zeros((480, 640, 3), dtype=np.uint8)
for tracker_type in (FaceTracker, PoseTracker):
    tracker = tracker_type()
    try:
        tracker.detect(frame, 1)
    finally:
        tracker.close()
'@
        Invoke-Checked 'Load face and pose models and process a test frame' $voicePython @('-c', $visionCheck)
        $checkArgs = @('-m', 'reachy_interview.demo_check')
        if ($Cpu) { $checkArgs += '--cpu' }
        if (!$SkipMelo) {
            if (!(Test-Path -LiteralPath $meloPython -PathType Leaf)) {
                throw 'MeloTTS is not installed. Run .\demo.ps1 Install or verify Windows speech with -SkipMelo.'
            }
            $checkArgs += @('--tts', 'MeloTTS')
        }
        Invoke-Checked 'Exercise Whisper, RAG, local Qwen and WAV synthesis' $voicePython $checkArgs
        if (!$NoSimulation) {
            Start-DemoSimulator
            $motionCheck = @'
from interview.motion import create_motion

simulator = create_motion("reachy")
try:
    simulator.play("nod")
finally:
    simulator.rest()
'@
            Invoke-Checked 'Send a nod to MuJoCo and return to the resting pose' $voicePython @('-c', $motionCheck)
        }
        Write-Host 'Automated checks passed. See README for live acceptance checks.'
        return
    }

    $demoArgs = @('main.py', '--resume', 'samples/resume.txt', '--job', 'samples/job.txt',
                  '--voice', 'local', '--llm', 'qwen', '--camera', "$Camera")
    if ($Cpu) { $demoArgs += @('--llm-cpu', '--stt-cpu') }
    if ($NoVision) { $demoArgs += '--no-vision' }
    if (!$NoSimulation) {
        Start-DemoSimulator
        $demoArgs += @('--motion', 'reachy')
    }
    Invoke-Checked 'Run the integrated interview' $voicePython $demoArgs
} finally {
    foreach ($name in $previousEnvironment.Keys) {
        if ($null -eq $previousEnvironment[$name]) {
            Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
        } else {
            [Environment]::SetEnvironmentVariable($name, $previousEnvironment[$name])
        }
    }
    Pop-Location
}
