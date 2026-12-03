$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
& ./.venv/Scripts/python.exe -m PyInstaller --noconfirm desktop.spec
if ($LASTEXITCODE -ne 0) { throw 'Desktop build failed.' }
$targetPath = Join-Path $PSScriptRoot 'dist/ResearchAgent'
Copy-Item -LiteralPath '桌面版使用说明.txt' -Destination (Join-Path $targetPath '使用说明.txt') -Force
Copy-Item -LiteralPath '方法清单.txt' -Destination (Join-Path $targetPath '方法清单.txt') -Force
Copy-Item -LiteralPath '数据处理说明.txt' -Destination (Join-Path $targetPath '数据处理说明.txt') -Force
Write-Output "Portable application: $targetPath"
