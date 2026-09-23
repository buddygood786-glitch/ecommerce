$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Write-Host "Start these in separate terminals:"
Write-Host "1. .\scripts\start_local_server.ps1"
Write-Host "2. cd apps\backend; Copy-Item .env.example .env -ErrorAction SilentlyContinue; npm start"
Write-Host "3. cd apps\frontend; Copy-Item .env.example .env -ErrorAction SilentlyContinue; npm run dev"
Write-Host "Open http://localhost:5173"
