# Lab 2 — Separate compilation: hai file .cu, một hàm device dùng chung
#
# Chạy từ thư mục này:   .\build.ps1
#
# Bước 0 (cho sẵn): thử build kiểu "whole program" như mọi lab trước.
#   -> nvcc sẽ báo lỗi vì kernel trong main.cu gọi silu() nằm ở act.cu.
#   Đọc kỹ thông báo lỗi, chép lại vào sổ tay.
Write-Host "== Buoc 0: whole-program (mong doi: LOI)" -ForegroundColor Yellow
$log = & nvcc -arch=native -Xcompiler /utf-8 main.cu act.cu -o whole.exe 2>&1
$log | ForEach-Object { "$_" } | Select-String "error|fatal|Unresolved"
Write-Host "nvcc exit code = $LASTEXITCODE"

# TODO(2a): build đúng bằng separate compilation (§7.2), theo 3 bước:
#   1. biên dịch từng file thành object có relocatable device code:
#        nvcc -arch=native -dc main.cu -o main.obj      (tương tự cho act.cu)
#   2. link cả hai object thành sepcomp.exe:
#        nvcc -arch=native main.obj act.obj -o sepcomp.exe
#   3. chạy .\sepcomp.exe -> phải in OK
Write-Host "== Buoc 1-3: separate compilation" -ForegroundColor Yellow
#>>>
nvcc -arch=native -Xcompiler /utf-8 -dc main.cu -o main.obj
nvcc -arch=native -Xcompiler /utf-8 -dc act.cu -o act.obj
nvcc -arch=native main.obj act.obj -o sepcomp.exe
.\sepcomp.exe
#<<<

# TODO(2b): build lần nữa với Link-Time Optimization (-dlto) ở cả bước -dc và bước link,
#   tạo sepcomp_lto.exe và chạy. Rồi so sánh register/kernel:
#        cuobjdump -res-usage sepcomp.exe   và   cuobjdump -res-usage sepcomp_lto.exe
#   Câu hỏi: vì sao LTO giúp được hàm nhỏ như silu() (gợi ý: inline qua biên file)?
Write-Host "== LTO" -ForegroundColor Yellow
#>>>
nvcc -arch=native -Xcompiler /utf-8 -dc -dlto main.cu -o main_lto.obj
nvcc -arch=native -Xcompiler /utf-8 -dc -dlto act.cu -o act_lto.obj
nvcc -arch=native -dlto main_lto.obj act_lto.obj -o sepcomp_lto.exe
.\sepcomp_lto.exe
cuobjdump -res-usage sepcomp.exe | Select-String "apply_silu" -Context 0,1
cuobjdump -res-usage sepcomp_lto.exe | Select-String "apply_silu" -Context 0,1
#<<<
