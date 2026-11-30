# get_model.ps1 — tải model TinyStories (kiến trúc Llama, định dạng llama2.c) + tokenizer
#
#   .\get_model.ps1                 # stories15M (~58 MB)
#   .\get_model.ps1 -Size 42M       # stories42M (~167 MB)
#   .\get_model.ps1 -Size 110M      # stories110M (~418 MB)
#
# Nguồn: Andrej Karpathy, repo llama2.c (MIT) và Hugging Face karpathy/tinyllamas.
# Model được huấn luyện trên bộ TinyStories — chỉ viết truyện thiếu nhi tiếng Anh đơn giản.
param([ValidateSet("15M", "42M", "110M")] [string]$Size = "15M")
$ErrorActionPreference = "Stop"
$dir = Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) "models"
New-Item -ItemType Directory -Force $dir | Out-Null

$files = @{
    "stories$Size.bin" = "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories$Size.bin"
    "tokenizer.bin"    = "https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin"
}
foreach ($name in $files.Keys) {
    $out = Join-Path $dir $name
    if (Test-Path $out) { Write-Host "da co $name"; continue }
    Write-Host "tai $name ..."
    Invoke-WebRequest -Uri $files[$name] -OutFile $out
}
Get-ChildItem $dir | Select-Object Name, @{n = "MB"; e = { [math]::Round($_.Length / 1MB, 1) } }
