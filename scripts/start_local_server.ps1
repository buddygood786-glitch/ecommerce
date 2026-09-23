$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$llamaServer = Join-Path $projectRoot "runtime\llama.cpp\llama-server.exe"
$modelFile = Join-Path $projectRoot "models\qwen3-vl-2b\Qwen3VL-2B-Instruct-Q4_K_M.gguf"
$projectorFile = Join-Path $projectRoot "models\qwen3-vl-2b\mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"

if (-not (Test-Path $llamaServer)) {
    throw "Missing llama-server.exe: $llamaServer"
}

if (-not (Test-Path $modelFile)) {
    throw "Missing Qwen3-VL model: $modelFile"
}

if (-not (Test-Path $projectorFile)) {
    throw "Missing Qwen3-VL vision projector: $projectorFile"
}

$threads = [Math]::Max(1, [Math]::Min(4, [int]([Environment]::ProcessorCount / 2)))

Write-Host "Starting local Qwen3-VL server..."
Write-Host "Model: $modelFile"
Write-Host "Vision projector: $projectorFile"
Write-Host "CPU threads: $threads"
Write-Host "Endpoint: http://127.0.0.1:8080"

& $llamaServer `
    --model $modelFile `
    --mmproj $projectorFile `
    --ctx-size 4096 `
    --threads $threads `
    --gpu-layers 0 `
    --no-mmproj-offload `
    --image-min-tokens 1024 `
    --host 127.0.0.1 `
    --port 8080
    