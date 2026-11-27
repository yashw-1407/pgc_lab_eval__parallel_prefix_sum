@echo off
cd /d "%~dp0"
if not exist results\new_run mkdir results\new_run
nvidia-smi > results\new_run\gpu_info.txt
nvcc --version > results\new_run\cuda_version.txt
nvcc -O2 -std=c++17 -arch=sm_89 main.cu -o scan.exe
if errorlevel 1 exit /b 1
scan.exe > results\new_run\execution_log.txt 2>&1
set RUN_STATUS=%errorlevel%
type results\new_run\execution_log.txt
exit /b %RUN_STATUS%
