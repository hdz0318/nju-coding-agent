param(
    [Parameter(Mandatory = $true)]
    [string]$TextPath,
    [Parameter(Mandatory = $true)]
    [string]$OutputPath
)

$ErrorActionPreference = 'Stop'
$text = Get-Content -LiteralPath $TextPath -Raw -Encoding UTF8
$voice = New-Object -ComObject SAPI.SpVoice
$chineseVoice = $voice.GetVoices() | Where-Object {
    $_.GetDescription() -match 'Chinese|Huihui'
} | Select-Object -First 1
if ($null -eq $chineseVoice) {
    throw 'No Simplified Chinese SAPI voice is installed.'
}

$stream = New-Object -ComObject SAPI.SpFileStream
$stream.Open($OutputPath, 3, $false)
try {
    $voice.Voice = $chineseVoice
    $voice.Rate = 2
    $voice.Volume = 100
    $voice.AudioOutputStream = $stream
    [void]$voice.Speak($text)
}
finally {
    $stream.Close()
}
