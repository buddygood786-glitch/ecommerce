<#
.SYNOPSIS
Convert a merged Hugging Face model (e.g. from merge_review_summarization_lora.py
or merge_product_copywriting_lora.py) into a quantized GGUF, matching the exact
llama.cpp version already installed in runtime/llama.cpp/.

Why this exists: llama.cpp's own conversion tooling (convert_hf_to_gguf.py) isn't
shipped with the prebuilt runtime binaries, and it's pinned to specific package
versions (notably transformers==4.57.6, numpy~=1.26.4) that conflict with this
project's training environment (transformers 5.x). This script fetches the
conversion script at the exact matching commit and runs it in an isolated venv,
so it never touches the main Python environment used for training.

.PARAMETER ModelDir
Path to the merged Hugging Face model directory (output of a merge_*.py script).

.PARAMETER OutFile
Path to write the final quantized .gguf to.

.PARAMETER QuantType
Quantization level passed to llama-quantize.exe. Default Q4_K_M, matching every
other model in this project.

.EXAMPLE
.\scripts\convert_to_gguf.ps1 -ModelDir models\qwen3-vl-2b-review-summarization-merged -OutFile models\review-summarization-gguf\review-summarization-Q4_K_M.gguf
#>
param(
    [Parameter(Mandatory = $true)][string]$ModelDir,
    [Parameter(Mandatory = $true)][string]$OutFile,
    [string]$QuantType = "Q4_K_M"
)
$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$runtimeDir = Join-Path $projectRoot "runtime\llama.cpp"
$llamaServer = Join-Path $runtimeDir "llama-server.exe"
$llamaQuantize = Join-Path $runtimeDir "llama-quantize.exe"
if (-not (Test-Path $llamaQuantize)) { throw "llama-quantize.exe not found in $runtimeDir. Run setup_local_model.ps1 first." }

$versionOutput = & $llamaServer --version 2>&1 | Out-String
if ($versionOutput -notmatch "commit ([0-9a-f]+)") { throw "Could not determine the installed llama.cpp commit from '$llamaServer --version'." }
$commit = $Matches[1]
Write-Host "Matching installed llama.cpp commit: $commit"

$work = Join-Path $env:TEMP "promoterx-gguf-convert"
$srcDir = Join-Path $work "llama-cpp-src"
$venvDir = Join-Path $work "venv"
New-Item -ItemType Directory -Force -Path $work | Out-Null

if (-not (Test-Path (Join-Path $srcDir ".git"))) {
    Write-Host "Fetching convert_hf_to_gguf.py + gguf-py + conversion/ at commit $commit..."
    git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git $srcDir
    Push-Location $srcDir
    git sparse-checkout init --cone
    git sparse-checkout set --skip-checks convert_hf_to_gguf.py gguf-py conversion requirements
    git checkout $commit
    Pop-Location
} else {
    Push-Location $srcDir
    $currentCommit = (git rev-parse HEAD).Trim()
    if ($currentCommit -ne $commit) {
        Write-Host "Cached checkout is at a different commit ($currentCommit); re-fetching $commit..."
        git fetch origin $commit
        git checkout $commit
    }
    Pop-Location
}

if (-not (Test-Path (Join-Path $venvDir "Scripts\python.exe"))) {
    Write-Host "Creating isolated venv for the pinned conversion dependencies (kept separate from the training environment)..."
    python -m venv $venvDir
    & (Join-Path $venvDir "Scripts\pip.exe") install -r (Join-Path $srcDir "requirements\requirements-convert_hf_to_gguf.txt")
}

$outDir = Split-Path -Parent $OutFile
if ($outDir -and -not (Test-Path $outDir)) { New-Item -ItemType Directory -Force -Path $outDir | Out-Null }
$f16File = Join-Path $work "intermediate-f16.gguf"

Write-Host "Converting $ModelDir to raw f16 GGUF..."
Push-Location $srcDir
& (Join-Path $venvDir "Scripts\python.exe") convert_hf_to_gguf.py (Resolve-Path $ModelDir) --outfile $f16File --outtype f16
Pop-Location
if ($LASTEXITCODE -ne 0) { throw "convert_hf_to_gguf.py failed" }

Write-Host "Quantizing to $QuantType..."
& $llamaQuantize $f16File $OutFile $QuantType
if ($LASTEXITCODE -ne 0) { throw "llama-quantize failed" }

Remove-Item -LiteralPath $f16File -Force
Write-Host "Done: $OutFile"
