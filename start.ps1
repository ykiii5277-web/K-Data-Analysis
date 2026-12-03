$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$portableExecutable = Join-Path $PSScriptRoot 'release/ResearchAgent-v1.0.0/ResearchAgent.exe'
$existingData = Join-Path $PSScriptRoot 'release/ResearchAgent/工作数据'
if (-not $env:RESEARCH_AGENT_HOME -and (Test-Path -LiteralPath $existingData -PathType Container)) {
    $env:RESEARCH_AGENT_HOME = $existingData
}
if (-not (Test-Path -LiteralPath $portableExecutable)) {
    $portableExecutable = Join-Path $PSScriptRoot 'dist/ResearchAgent/ResearchAgent.exe'
}
if (Test-Path -LiteralPath $portableExecutable) {
    & $portableExecutable
    exit
}
$pythonPath = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Python environment setup failed.' }
    & $pythonPath -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
}
& $pythonPath desktop_app.py
