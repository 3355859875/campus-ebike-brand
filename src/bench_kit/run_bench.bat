@echo off
rem 一键测速（Windows）。用法：双击，或在命令行里 run_bench.bat [bench.py 的参数，例如 --limit 20]
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
set "UV=uv"
where uv >nul 2>nul || set "UV=%USERPROFILE%\.local\bin\uv.exe"
if not "%UV%"=="uv" if not exist "%UV%" (
  echo 没找到 uv，正在自动安装……
  powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
)
if not "%UV%"=="uv" if not exist "%UV%" (
  echo uv 没装上，检查能不能上网，再双击一次。
  pause
  exit /b 1
)
"%UV%" sync --frozen || (echo 依赖安装失败 & pause & exit /b 1)
"%UV%" run --frozen python src\bench.py %*
pause
