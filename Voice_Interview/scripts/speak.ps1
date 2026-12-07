param([string]$TextPath, [string]$WavPath)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $ko = $voice.GetInstalledVoices() | Where-Object {
        $_.Enabled -and $_.VoiceInfo.Culture.Name -eq 'ko-KR'
    } | Select-Object -First 1
    if (!$ko) { throw 'No Korean Windows TTS voice installed.' }
    $voice.SelectVoice($ko.VoiceInfo.Name)
    $voice.SetOutputToWaveFile($WavPath)
    $voice.Speak([IO.File]::ReadAllText($TextPath, [Text.Encoding]::UTF8))
} finally {
    $voice.Dispose()
}
