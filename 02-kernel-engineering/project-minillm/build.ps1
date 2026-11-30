# build.ps1 — build mini-LLM engine
#
#   .\build.ps1                    # build bản bạn làm (exercises/)  -> bin\exercises\minillm.exe
#   .\build.ps1 -Src solutions     # build lời giải                   -> bin\solutions\minillm.exe
#
# Host code dùng AVX2 intrinsics + OpenMP; device code build cho GPU đang cắm (-arch=native).
param(
    [string]$Src = "exercises",
    [string]$Arch = "native"
)
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$srcDir = Join-Path $here $Src
$binDir = Join-Path $here "bin\$Src"
New-Item -ItemType Directory -Force $binDir | Out-Null
$exe = Join-Path $binDir "minillm.exe"
Write-Host "nvcc $Src\minillm.cu -> bin\$Src\minillm.exe" -ForegroundColor Cyan
# -diag-suppress 177: bỏ cảnh báo "biến khai báo nhưng chưa dùng" khi các TODO còn trống
& nvcc -O3 "-arch=$Arch" -std=c++17 -lineinfo -diag-suppress 177 -Xcompiler "/utf-8,/openmp,/arch:AVX2,/O2" -I $srcDir -o $exe (Join-Path $srcDir "minillm.cu")
if ($LASTEXITCODE -ne 0) { Write-Error "Build loi" }
