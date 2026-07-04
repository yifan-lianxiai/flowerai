@echo off
setlocal enabledelayedexpansion

REM 一键自动评估：按顺序尝试多个 Python 环境，先验证能 import tensorflow，再执行 evaluate_model.py

set "SCRIPT_DIR=%~dp0"
set "EVAL_SCRIPT=%SCRIPT_DIR%evaluate_model.py"

if not exist "%EVAL_SCRIPT%" (
  echo [ERROR] Not found: "%EVAL_SCRIPT%"
  exit /b 1
)

REM 候选 Python 路径（按优先级）
set "PY1=d:\Flowerai\daima\.venv\Scripts\python.exe"
set "PY2=d:\Flowerai\venv\Scripts\python.exe"
set "PY3=python"

set "SELECTED_PY="

for %%P in ("%PY1%" "%PY2%" "%PY3%") do (
  set "CAND=%%~P"
  echo.
  echo [CHECK] Trying !CAND!

  if /I "!CAND!"=="python" (
    python -c "import tensorflow as tf; print(tf.__version__)" >nul 2>&1
    if !errorlevel! equ 0 (
      set "SELECTED_PY=!CAND!"
      echo   - OK: TensorFlow runtime available.
      goto :found_python
    ) else (
      echo   - FAIL: cannot import tensorflow here.
    )
  ) else (
    if not exist "!CAND!" (
      echo   - skip: file not found
    ) else (
      "!CAND!" -c "import tensorflow as tf; print(tf.__version__)" >nul 2>&1
      if !errorlevel! equ 0 (
        set "SELECTED_PY=!CAND!"
        echo   - OK: TensorFlow runtime available.
        goto :found_python
      ) else (
        echo   - FAIL: cannot import tensorflow here.
      )
    )
  )
)

echo.
echo [ERROR] No usable Python environment found.
echo Please check AppLocker/WDAC policy or reinstall TensorFlow in an allowed path.
exit /b 2

:found_python
echo.
echo [RUN] Using: "%SELECTED_PY%"
echo [RUN] Script: "%EVAL_SCRIPT%"
echo.

REM 默认附带 --preprocess efficientnet，你也可以在后面继续追加参数
if /I "%SELECTED_PY%"=="python" (
  python "%EVAL_SCRIPT%" --preprocess efficientnet %*
) else (
  "%SELECTED_PY%" "%EVAL_SCRIPT%" --preprocess efficientnet %*
)

set "RC=%errorlevel%"
echo.
if %RC% equ 0 (
  echo [DONE] Evaluation completed successfully.
) else (
  echo [DONE] Evaluation exited with code %RC%.
)
exit /b %RC%
