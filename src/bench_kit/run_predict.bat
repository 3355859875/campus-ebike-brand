@echo off
rem 课程接口：对 images\ 里的图片识别，每张输出一个 VOC xml 到 output\。
rem 用法：run_predict.bat [模型方案，默认 whole_int8]   例如 run_predict.bat whole
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
set "MODEL=%~1"
if "%MODEL%"=="" set "MODEL=whole_int8"
set "UV=uv"
where uv >nul 2>nul || set "UV=%USERPROFILE%\.local\bin\uv.exe"
"%UV%" sync --frozen || (echo 依赖安装失败 & pause & exit /b 1)
"%UV%" run --frozen python src\predict.py -dir images -model models\%MODEL% -out output\%MODEL% -device cpu
pause
