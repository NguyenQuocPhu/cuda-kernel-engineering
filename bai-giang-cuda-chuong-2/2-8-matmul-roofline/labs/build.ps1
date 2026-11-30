# build.ps1 — biên dịch các lab (Windows, PowerShell)
#
#   .\build.ps1                          # build mọi lab trong exercises/ (bản bạn làm)
#   .\build.ps1 -Src solutions           # build lời giải
#   .\build.ps1 -Lab lab2                # chỉ build lab có tên bắt đầu bằng "lab2"
#   .\build.ps1 -Lab lab2 -Run           # build rồi chạy luôn
#   .\build.ps1 -Lab lab2 -Run -Args "--n 4096"   # truyền tham số cho chương trình
#   .\build.ps1 -Lab lab1 -Flags "-use_fast_math" -Out fast -Run   # thêm cờ nvcc, đặt tên exe riêng
#
# File .cu  -> nvcc  (cần CUDA Toolkit + Visual Studio Build Tools)
# File .cpp -> cl.exe với /O2 /arch:AVX2 /openmp (lab CPU)
# Cờ riêng của từng lab ghi trong file nguồn, ví dụ:   // nvcc-flags: -lcublas
#                                                     // cl-flags: /fp:fast
#
# Nếu báo không tìm thấy cl.exe: mở "Developer PowerShell for VS" rồi chạy lại.
# File này được đồng bộ từ tools/labkit/ — đừng sửa trực tiếp trong thư mục lab.

param(
    [string]$Src = "exercises",
    [string]$Lab = "",
    [string]$Arch = "native",
    [Alias("Args")] [string]$RunArgs = "",   # không đặt tên $Args: trùng biến tự động của PowerShell
    [string]$Flags = "",
    [string]$Out = "",
    [switch]$Run
)

$ErrorActionPreference = "Stop"
$here   = Split-Path -Parent $MyInvocation.MyCommand.Path
$srcDir = Join-Path $here $Src
$binDir = Join-Path $here "bin\$Src"
$objDir = Join-Path $binDir "obj"
New-Item -ItemType Directory -Force $binDir, $objDir | Out-Null

$files = Get-ChildItem $srcDir -File | Where-Object { $_.Name -match '^lab.*\.(cu|cpp)$' } | Sort-Object Name
if ($Lab) { $files = $files | Where-Object { $_.BaseName -like "$Lab*" } }
if (-not $files) { Write-Error "Không tìm thấy lab nào khớp '$Lab' trong $srcDir" }

# cl.exe cần biến môi trường INCLUDE/LIB của Visual Studio. Nếu chưa có (đang ở
# PowerShell thường, không phải "Developer PowerShell"), tự nạp từ vcvars64.bat.
function Import-VsEnv {
    if ($env:INCLUDE -and ($env:INCLUDE -match "MSVC")) { return }
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { Write-Error "Không tìm thấy Visual Studio (vswhere.exe). Hãy mở Developer PowerShell for VS." }
    $env:PATH = "$(Split-Path $vswhere);$env:PATH"   # vcvars64.bat tự gọi vswhere
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    $bat = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
    if (-not (Test-Path $bat)) { Write-Error "Không tìm thấy vcvars64.bat trong $vs" }
    cmd /c "`"$bat`" >nul && set" | ForEach-Object {
        if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] }
    }
}

function Get-Flags($file, $tag) {
    $m = Get-Content $file.FullName -TotalCount 40 | Select-String -Pattern "^\s*//\s*$tag\s*:\s*(.+)$"
    if ($m) { return ($m.Matches[0].Groups[1].Value.Trim() -split '\s+') }
    return @()
}

foreach ($f in $files) {
    $name = if ($Out) { "$($f.BaseName)_$Out" } else { $f.BaseName }
    $exe = Join-Path $binDir ($name + ".exe")
    Write-Host "build $($f.Name) $Flags -> bin\$Src\$name.exe" -ForegroundColor Cyan
    if ($f.Extension -eq ".cu") {
        $extra = @(Get-Flags $f "nvcc-flags") + @(if ($Flags) { $Flags -split '\s+' })
        & nvcc -O3 "-arch=$Arch" -std=c++17 -lineinfo -Xcompiler "/utf-8,/openmp" -I $srcDir -o $exe $f.FullName @extra
    } else {
        Import-VsEnv
        $extra = @(Get-Flags $f "cl-flags") + @(if ($Flags) { $Flags -split '\s+' })
        & cl /nologo /O2 /arch:AVX2 /openmp /EHsc /std:c++17 /utf-8 /I $srcDir "/Fo$objDir\" "/Fe$exe" $f.FullName @extra | Out-Host
    }
    if ($LASTEXITCODE -ne 0) { Write-Error "Build lỗi: $($f.Name)" }
    if ($Run) {
        if ($RunArgs) { & $exe ($RunArgs -split '\s+') } else { & $exe }
        $runCode = $LASTEXITCODE
        Write-Host ""
    }
}
# Trả về mã thoát của chương trình lab (khác 0 khi lab tự báo FAIL / lỗi CUDA).
if ($Run -and $runCode) { exit $runCode }
