@echo off
rem 一键测速（Windows）。用法：双击，或在命令行里 run_bench.bat [bench.py 的参数，例如 --limit 20]
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
set "UV=uv"
where uv >nul 2>nul || set "UV=%USERPROFILE%\.local\bin\uv.exe"
if not exist "%UV%" if "%UV%" neq "uv" (
  echo 没找到 uv。先在 PowerShell 里运行：
  echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 ^| iex"
  echo 装完重新打开命令行窗口，再运行本脚本。
  pause
  exit /b 1
)
"%UV%" sync --frozen || (echo 依赖安装失败 & pause & exit /b 1)
"%UV%" run --frozen python src\bench.py %*
pause
