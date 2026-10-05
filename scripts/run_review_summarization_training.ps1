$env:TMP = "D:\tmp"
$env:TEMP = "D:\tmp"
if (-not (Test-Path "D:\tmp")) { New-Item -ItemType Directory -Path "D:\tmp" -Force | Out-Null }
if (-not (Test-Path "D:\projects\ecommerce\.runlogs")) { New-Item -ItemType Directory -Path "D:\projects\ecommerce\.runlogs" -Force | Out-Null }
Set-Location "D:\projects\ecommerce"
& python scripts\train_review_summarization_lora.py *> "D:\projects\ecommerce\.runlogs\review_summarization_train.log"
