$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$runtimeDir = Join-Path $projectRoot "runtime\llama.cpp"
$modelDir = Join-Path $projectRoot "models\qwen3-vl-2b"
$modelFile = Join-Path $modelDir "Qwen3VL-2B-Instruct-Q4_K_M.gguf"
$projectorFile = Join-Path $modelDir "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"

New-Item -ItemType Directory -Force -Path $runtimeDir, $modelDir | Out-Null

if (-not (Test-Path (Join-Path $runtimeDir "llama-cli.exe"))) {
    Write-Host "Downloading llama.cpp for Windows..."
    $releases = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
    $asset = $releases.assets |
        Where-Object { $_.name -like "*bin-win-cpu-x64.zip" } |
        Select-Object -First 1
    if (-not $asset) {
        throw "No recent Windows CPU llama.cpp package was found."
    }
    $archive = Join-Path $env:TEMP $asset.name
    Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $archive
    Expand-Archive -LiteralPath $archive -DestinationPath $runtimeDir -Force
    Remove-Item -LiteralPath $archive -Force
}

$downloads = @(
    @{
        Path = $modelFile
        Url = "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/Qwen3VL-2B-Instruct-Q4_K_M.gguf?download=true"
    },
    @{
        Path = $projectorFile
        Url = "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf?download=true"
    }
)

foreach ($download in $downloads) {
    if (-not (Test-Path $download.Path)) {
        Write-Host "Downloading $(Split-Path -Leaf $download.Path)..."
        & "$env:SystemRoot\System32\curl.exe" -L --fail --retry 5 --continue-at - --output $download.Path $download.Url
        if ($LASTEXITCODE -ne 0) {
            throw "Download failed: $($download.Path)"
        }
    }
}

Write-Host "Local Qwen3-VL installation is ready."

