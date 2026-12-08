@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
if not "%~1"=="" goto once
echo DiyAgent - type a task and press Enter. Empty line quits.
echo.
:ask
set "TASK="
set /p "TASK=task: "
if not defined TASK goto done
uv run --quiet python -m diyagent "!TASK!"
echo.
goto ask
:once
uv run --quiet python -m diyagent %*
exit /b %ERRORLEVEL%
:done
exit /b 0
